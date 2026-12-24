from datetime import date, timedelta

from django.contrib.auth import get_user_model
from django.core import mail
from django.test import TestCase
from django.urls import reverse
from django.utils import timezone

from tracker.analytics import (
    BASELINE_STANDARD,
    PERIMENOPAUSE_MIN_DATA_MSG,
    build_dashboard_analytics,
    extract_cycle_gaps,
    predict_next_cycle,
)
from tracker.models import CycleEntry, DailyLog, EmailOTP

User = get_user_model()


class PopFloAnalyticsTests(TestCase):
    def test_standard_baseline_under_three_cycles(self):
        res = predict_next_cycle([28, 29], mode="standard", user_features={"last_start_date": date(2026, 1, 1)})
        self.assertTrue(res["ready"])
        self.assertEqual(res["source"], "baseline")
        self.assertEqual(res["center_stat"], BASELINE_STANDARD["mean"])
        self.assertEqual(res["variability_stat"], BASELINE_STANDARD["std"])
        self.assertEqual(res["min_range"], 22)
        self.assertEqual(res["max_range"], 36)
        self.assertIsNotNone(res["next_period_start"])

    def test_perimenopause_under_three_cycles_message(self):
        res = predict_next_cycle([35, 62], mode="perimenopause", user_features={"last_start_date": date(2026, 1, 1)})
        self.assertFalse(res["ready"])
        self.assertEqual(res["source"], "insufficient_data")
        self.assertEqual(res["message"], PERIMENOPAUSE_MIN_DATA_MSG)

    def test_gap_limits_standard_vs_perimenopause(self):
        starts = [date(2025, 1, 1), date(2025, 1, 29), date(2025, 6, 18)]  # 28d, 140d
        std_gaps = extract_cycle_gaps(starts, mode="standard")
        peri_gaps = extract_cycle_gaps(starts, mode="perimenopause")

        self.assertTrue(std_gaps[0]["in_range"])
        self.assertFalse(std_gaps[1]["in_range"])  # 140d > 90d in standard

        self.assertTrue(peri_gaps[0]["in_range"])
        self.assertTrue(peri_gaps[1]["in_range"])  # 140d <= 180d in perimenopause

    def test_iqr_outlier_excluded_in_standard_and_skew_uses_median(self):
        # Outlier 65 excluded in standard mode
        res_std = predict_next_cycle([28, 28, 29, 27, 65], mode="standard")
        self.assertIn(65, res_std["outliers"])
        self.assertAlmostEqual(res_std["center_stat"], 28.0, places=1)

        # Strongly skewed in perimenopause -> median_iqr
        res_peri = predict_next_cycle([28, 29, 30, 31, 95], mode="perimenopause")
        self.assertTrue(res_peri["ready"])
        self.assertEqual(res_peri["method"], "median_iqr")
        self.assertGreaterEqual(res_peri["spread_days"], 4)

    def test_build_dashboard_analytics_phase_mapping(self):
        today = date(2026, 3, 15)
        cycles = [
            {"id": 1, "start_date": date(2026, 1, 1), "end_date": date(2026, 1, 5), "period_length": 5, "flow": "medium"},
            {"id": 2, "start_date": date(2026, 1, 29), "end_date": date(2026, 2, 2), "period_length": 5, "flow": "heavy"},
            {"id": 3, "start_date": date(2026, 2, 26), "end_date": date(2026, 3, 2), "period_length": 5, "flow": "medium"},
        ]
        logs = [
            {"id": 1, "date": date(2026, 2, 27), "flow": "heavy", "mood": "low", "symptoms": ["cramps", "fatigue"], "energy_level": 2},
            {"id": 2, "date": date(2026, 3, 12), "flow": None, "mood": "energetic", "symptoms": ["hot_flashes"], "energy_level": 4},
        ]
        data = build_dashboard_analytics(cycles, logs, mode="standard", today=today)
        self.assertEqual(data["cycle_day"], 18)
        self.assertEqual(data["doctor_summary"]["period_count"], 3)
        self.assertTrue(data["trend_chart"]["show_normal_band"])
        self.assertTrue(data["recurring_by_phase"])


class PopFloAuthAndOTPTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(
            username="alice",
            email="alice@example.com",
            password="password123",
            first_name="Alice",
        )
        self.user.profile.onboarding_complete = True
        self.user.profile.save()

    def test_signin_with_email_or_username(self):
        r1 = self.client.post(reverse("auth"), {"action": "signin", "identifier": "alice", "password": "password123"})
        self.assertRedirects(r1, reverse("dashboard"))
        self.client.logout()

        r2 = self.client.post(reverse("auth"), {"action": "signin", "identifier": "alice@example.com", "password": "password123"})
        self.assertRedirects(r2, reverse("dashboard"))

    def test_otp_flow_and_single_use(self):
        self.client.post(reverse("auth"), {"action": "request_otp", "otp_identifier": "alice@example.com"})
        self.assertEqual(len(mail.outbox), 1)
        otp = EmailOTP.objects.get(user=self.user)
        self.assertFalse(otp.is_used)

        # Extract 6-digit code from email body
        import re
        match = re.search(r"\b(\d{6})\b", mail.outbox[0].body)
        self.assertIsNotNone(match)
        code = match.group(1)
        self.assertNotEqual(otp.code_hash, code)  # stored hashed

        # Verify signs user in and optionally resets password
        r = self.client.post(
            reverse("auth"),
            {
                "action": "verify_otp",
                "otp_email": "alice@example.com",
                "otp_code": code,
                "new_password": "newpassword456",
            },
        )
        self.assertRedirects(r, reverse("dashboard"))
        otp.refresh_from_db()
        self.assertTrue(otp.is_used)

        # Reuse should fail
        ok, _ = otp.verify(code)
        self.assertFalse(ok)

    def test_otp_expiry(self):
        otp, code = EmailOTP.issue_for_user(self.user)
        otp.expires_at = timezone.now() - timedelta(seconds=1)
        otp.save(update_fields=["expires_at"])
        ok, msg = otp.verify(code)
        self.assertFalse(ok)
        self.assertIn("expired", msg.lower())

    def test_otp_lockout_after_five_attempts(self):
        otp, code = EmailOTP.issue_for_user(self.user)
        wrong = "000000" if code != "000000" else "999999"
        for _ in range(5):
            ok, _ = otp.verify(wrong)
            self.assertFalse(ok)
        otp.refresh_from_db()
        self.assertEqual(otp.attempts, 5)
        self.assertTrue(otp.is_used)
        # Even right code fails once locked
        ok, _ = otp.verify(code)
        self.assertFalse(ok)


class PopFloIsolationAndViewsTests(TestCase):
    def setUp(self):
        self.u1 = User.objects.create_user(username="maya", email="maya@example.com", password="password123")
        self.u2 = User.objects.create_user(username="priya", email="priya@example.com", password="password123")
        self.u1.profile.onboarding_complete = True
        self.u1.profile.save()
        self.u2.profile.onboarding_complete = True
        self.u2.profile.save()

        self.c1 = CycleEntry.objects.create(user=self.u1, start_date=date(2026, 1, 10), end_date=date(2026, 1, 14), flow="medium")
        self.c2 = CycleEntry.objects.create(user=self.u2, start_date=date(2026, 2, 1), end_date=date(2026, 2, 5), flow="heavy", notes="private-u2")
        DailyLog.objects.create(user=self.u1, date=date(2026, 1, 11), mood="calm", symptoms=["cramps"], energy_level=3)

    def test_auth_required_redirect(self):
        for name in ("dashboard", "history", "onboarding", "export_csv"):
            r = self.client.get(reverse(name))
            self.assertEqual(r.status_code, 302)
            self.assertIn(reverse("auth"), r["Location"])

    def test_user_isolation_edit_delete_export(self):
        self.client.force_login(self.u1)

        # Cannot edit or delete u2's cycle
        r_edit = self.client.post(reverse("edit_cycle", args=[self.c2.pk]), {"start_date": "2026-02-02", "flow": "light"})
        self.assertEqual(r_edit.status_code, 404)
        r_del = self.client.post(reverse("delete_cycle", args=[self.c2.pk]))
        self.assertEqual(r_del.status_code, 404)
        self.assertTrue(CycleEntry.objects.filter(pk=self.c2.pk).exists())

        # CSV export only contains u1's records
        r_csv = self.client.get(reverse("export_csv"))
        body = r_csv.content.decode("utf-8")
        self.assertIn("2026-01-10", body)
        self.assertNotIn("private-u2", body)

    def test_onboarding_skip_vs_bulk(self):
        # Skip flow
        u_skip = User.objects.create_user(username="skipper", email="skip@example.com", password="password123")
        self.client.force_login(u_skip)
        r_get = self.client.get(reverse("onboarding"))
        self.assertEqual(r_get.status_code, 200)
        r_skip = self.client.post(reverse("onboarding"), {"action": "skip"})
        self.assertRedirects(r_skip, reverse("dashboard"))
        u_skip.profile.refresh_from_db()
        self.assertTrue(u_skip.profile.onboarding_complete)
        self.assertEqual(CycleEntry.objects.filter(user=u_skip).count(), 0)

        # Bulk flow
        u_bulk = User.objects.create_user(username="bulker", email="bulk@example.com", password="password123")
        self.client.force_login(u_bulk)
        r_bulk = self.client.post(
            reverse("onboarding"),
            {
                "action": "save",
                "age": "47",
                "height_cm": "164",
                "tracking_mode": "perimenopause",
                "bulk_start": ["2025-11-01", "2025-12-10", "2026-02-15"],
                "bulk_end": ["2025-11-05", "2025-12-14", ""],
                "bulk_flow": ["medium", "heavy", "light"],
            },
        )
        self.assertRedirects(r_bulk, reverse("dashboard"))
        u_bulk.profile.refresh_from_db()
        self.assertEqual(u_bulk.profile.tracking_mode, "perimenopause")
        self.assertEqual(CycleEntry.objects.filter(user=u_bulk).count(), 3)

    def test_template_and_pwa_endpoints_render(self):
        self.assertEqual(self.client.get(reverse("auth")).status_code, 200)
        self.assertEqual(self.client.get(reverse("manifest")).status_code, 200)
        self.assertEqual(self.client.get(reverse("serviceworker")).status_code, 200)

        self.client.force_login(self.u1)
        r_dash = self.client.get(reverse("dashboard"))
        self.assertEqual(r_dash.status_code, 200)
        self.assertContains(r_dash, "cycleTrendChart")

        r_hist = self.client.get(reverse("history"))
        self.assertEqual(r_hist.status_code, 200)
        self.assertContains(r_hist, "Quick Add Past Cycles")
