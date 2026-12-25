import calendar
import csv
import json
from datetime import date, timedelta
from pathlib import Path

from django.conf import settings
from django.contrib import messages
from django.contrib.auth import authenticate, get_user_model, login, logout
from django.contrib.auth.decorators import login_required
from django.core.mail import send_mail
from django.core.validators import validate_email
from django.core.exceptions import ValidationError
from django.db.models import Q
from django.http import HttpResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.utils import timezone
from django.views.decorators.http import require_POST

from tracker.analytics import build_dashboard_analytics
from tracker.models import (
    FLOW_CHOICES,
    MOOD_CHOICES,
    SYMPTOM_CHOICES,
    TRACKING_MODE_CHOICES,
    VALID_SYMPTOMS,
    CycleEntry,
    DailyLog,
    EmailOTP,
    UserProfile,
)

User = get_user_model()
import logging
logger = logging.getLogger(__name__)


def _get_or_create_profile(user) -> UserProfile:
    profile, _ = UserProfile.objects.get_or_create(
        user=user,
        defaults={"display_name": user.first_name or user.username},
    )
    return profile


def _parse_date(raw: str | None) -> date | None:
    if not raw:
        return None
    try:
        return date.fromisoformat(raw.strip())
    except ValueError:
        return None


def _parse_int(raw: str | None, min_val: int, max_val: int) -> int | None:
    if not raw or not str(raw).strip():
        return None
    try:
        val = int(str(raw).strip())
        if min_val <= val <= max_val:
            return val
    except ValueError:
        return None
    return None


def _parse_float(raw: str | None, min_val: float, max_val: float) -> float | None:
    if not raw or not str(raw).strip():
        return None
    try:
        val = float(str(raw).strip())
        if min_val <= val <= max_val:
            return val
    except ValueError:
        return None
    return None


def _serialize_cycles(qs) -> list[dict]:
    return [
        {
            "id": c.id,
            "start_date": c.start_date,
            "end_date": c.end_date,
            "period_length": c.period_length,
            "flow": c.flow,
            "notes": c.notes,
        }
        for c in qs
    ]


def _serialize_logs(qs) -> list[dict]:
    return [
        {
            "id": log.id,
            "date": log.date,
            "flow": log.flow,
            "mood": log.mood,
            "symptoms": log.clean_symptoms(),
            "energy_level": log.energy_level,
        }
        for log in qs
    ]


def auth_view(request):
    if request.user.is_authenticated:
        profile = _get_or_create_profile(request.user)
        if not profile.onboarding_complete:
            return redirect("onboarding")
        return redirect("dashboard")

    active_tab = request.GET.get("tab", "signin")
    if active_tab not in ("signin", "signup", "forgot", "verify"):
        active_tab = "signin"

    otp_email = request.session.get("otp_reset_email", "")

    if request.method == "POST":
        action = request.POST.get("action", "signin")

        if action == "signup":
            active_tab = "signup"
            username = (request.POST.get("username") or "").strip()
            email = (request.POST.get("email") or "").strip().lower()
            password = request.POST.get("password") or ""
            display_name = (request.POST.get("display_name") or username).strip()

            if not username:
                messages.error(request, "Please enter a username.")
            elif not email:
                messages.error(request, "Please enter an email address.")
            else:
                try:
                    validate_email(email)
                except ValidationError:
                    messages.error(request, "Please enter a valid email address.")
                    return render(request, "auth.html", {"active_tab": active_tab, "otp_email": otp_email})

                if User.objects.filter(username__iexact=username).exists():
                    messages.error(request, "That username is already taken.")
                elif User.objects.filter(email__iexact=email).exists():
                    messages.error(request, "An account with that email already exists.")
                elif len(password) < 6:
                    messages.error(request, "Password must be at least 6 characters.")
                else:
                    user = User.objects.create_user(
                        username=username,
                        email=email,
                        password=password,
                        first_name=display_name[:30],
                    )
                    profile = _get_or_create_profile(user)
                    profile.display_name = display_name[:100]
                    profile.save(update_fields=["display_name"])
                    login(request, user)
                    return redirect("onboarding")

        elif action == "signin":
            active_tab = "signin"
            identifier = (request.POST.get("identifier") or "").strip()
            password = request.POST.get("password") or ""

            user = None
            if identifier:
                matched = User.objects.filter(
                    Q(username__iexact=identifier) | Q(email__iexact=identifier)
                ).first()
                if matched:
                    user = authenticate(request, username=matched.username, password=password)

            if user is not None:
                login(request, user)
                profile = _get_or_create_profile(user)
                if not profile.onboarding_complete:
                    return redirect("onboarding")
                return redirect("dashboard")
            messages.error(request, "Invalid username/email or password.")

        elif action == "request_otp":
            active_tab = "forgot"
            identifier = (request.POST.get("otp_identifier") or "").strip()
            try:
                matched = User.objects.filter(
                    Q(email__iexact=identifier) | Q(username__iexact=identifier)
                ).first()
                if matched and matched.email:
                    _, code = EmailOTP.issue_for_user(matched)
                    send_mail(
                        subject="Your PopFlo One-Time Login Code",
                        message=(
                            f"Hi {matched.first_name or matched.username},\n\n"
                            f"Your 6-digit PopFlo verification code is: {code}\n"
                            "It expires in 5 minutes and can be used once.\n\n"
                            "If you did not request this, you can safely ignore this email."
                        ),
                        from_email=settings.DEFAULT_FROM_EMAIL,
                        recipient_list=[matched.email],
                        fail_silently=False,
                    )
                    otp_email = matched.email
                else:
                    otp_email = identifier

                request.session["otp_reset_email"] = otp_email
                active_tab = "verify"
                messages.info(
                    request,
                    "If an account matches that email, a 6-digit code has been sent (valid for 5 minutes).",
                )
            except Exception as e:
                logger.exception("OTP request failed")
                print("OTP ERROR:", type(e).__name__, e, flush=True)
                messages.error(request, "Could not send the code. Please try again.")

        elif action == "verify_otp":
            active_tab = "verify"
            email_val = (request.POST.get("otp_email") or otp_email).strip().lower()
            code = (request.POST.get("otp_code") or "").strip()
            new_password = request.POST.get("new_password") or ""
            otp_email = email_val

            matched = User.objects.filter(email__iexact=email_val).first()
            otp = EmailOTP.objects.filter(user=matched, is_used=False).order_by("-created_at").first() if matched else None

            if not matched or not otp:
                messages.error(request, "No active code found. Please request a new 6-digit code.")
            else:
                ok, msg = otp.verify(code)
                if ok:
                    if new_password:
                        if len(new_password) < 6:
                            messages.warning(
                                request,
                                "Signed in! New password was too short (min 6 chars), so your previous password was kept.",
                            )
                        else:
                            matched.set_password(new_password)
                            matched.save(update_fields=["password"])
                            messages.success(request, "Password updated and signed in.")
                    else:
                        messages.success(request, "Signed in with your one-time code.")
                    request.session.pop("otp_reset_email", None)
                    login(request, matched)
                    profile = _get_or_create_profile(matched)
                    return redirect("dashboard" if profile.onboarding_complete else "onboarding")
                messages.error(request, msg)

    return render(
        request,
        "auth.html",
        {
            "active_tab": active_tab,
            "otp_email": otp_email,
        },
    )


def logout_view(request):
    logout(request)
    messages.info(request, "You have been signed out.")
    return redirect("auth")


@login_required
def onboarding_view(request):
    profile = _get_or_create_profile(request.user)
    if request.method == "POST":
        action = request.POST.get("action", "save")
        if action == "skip":
            profile.onboarding_complete = True
            profile.save(update_fields=["onboarding_complete"])
            messages.success(request, "Welcome to PopFlo! Log your first period whenever you're ready.")
            return redirect("dashboard")

        age = _parse_int(request.POST.get("age"), 10, 100)
        height_cm = _parse_float(request.POST.get("height_cm"), 80, 250)
        mode = request.POST.get("tracking_mode", "standard")
        if mode not in ("standard", "perimenopause"):
            mode = "perimenopause" if (age is not None and age >= 45) else "standard"

        profile.age = age
        profile.height_cm = height_cm
        profile.tracking_mode = mode
        profile.onboarding_complete = True
        profile.save()

        # Optional bulk past period dates (up to 6 rows)
        starts = request.POST.getlist("bulk_start")
        ends = request.POST.getlist("bulk_end")
        flows = request.POST.getlist("bulk_flow")
        added = 0
        for idx, raw_start in enumerate(starts):
            s_date = _parse_date(raw_start)
            if not s_date:
                continue
            e_date = _parse_date(ends[idx]) if idx < len(ends) else None
            if e_date and e_date < s_date:
                e_date = None
            flow_val = flows[idx] if idx < len(flows) and flows[idx] in dict(FLOW_CHOICES) else "medium"
            if not CycleEntry.objects.filter(user=request.user, start_date=s_date).exists():
                CycleEntry.objects.create(
                    user=request.user,
                    start_date=s_date,
                    end_date=e_date,
                    flow=flow_val,
                )
                added += 1

        if added:
            messages.success(request, f"Profile saved and {added} past period{'s' if added != 1 else ''} added.")
        else:
            messages.success(request, "Profile saved! Welcome to PopFlo.")
        return redirect("dashboard")

    return render(
        request,
        "onboarding.html",
        {
            "profile": profile,
            "flow_choices": FLOW_CHOICES,
            "bulk_rows": range(6),
            "today_iso": date.today().isoformat(),
        },
    )


@login_required
def dashboard_view(request):
    profile = _get_or_create_profile(request.user)
    if not profile.onboarding_complete:
        return redirect("onboarding")

    today = timezone.localdate()
    cycles_qs = CycleEntry.objects.filter(user=request.user).order_by("-start_date", "-id")
    logs_qs = DailyLog.objects.filter(user=request.user).order_by("-date", "-id")

    analytics = build_dashboard_analytics(
        cycles=_serialize_cycles(cycles_qs),
        daily_logs=_serialize_logs(logs_qs),
        mode=profile.tracking_mode,
        today=today,
    )
    today_log = DailyLog.objects.filter(user=request.user, date=today).first()
    today_symptoms = today_log.clean_symptoms() if today_log else []

    return render(
        request,
        "dashboard.html",
        {
            "profile": profile,
            "analytics": analytics,
            "today": today,
            "today_iso": today.isoformat(),
            "today_log": today_log,
            "today_symptoms": today_symptoms,
            "flow_choices": FLOW_CHOICES,
            "mood_choices": MOOD_CHOICES,
            "symptom_choices": SYMPTOM_CHOICES,
            "trend_chart_json": json.dumps(analytics["trend_chart"]),
            "symptom_chart_json": json.dumps(analytics["symptom_chart"]),
            "recent_cycles": cycles_qs[:5],
        },
    )


@login_required
@require_POST
def log_period_view(request):
    start_date = _parse_date(request.POST.get("start_date")) or timezone.localdate()
    end_date = _parse_date(request.POST.get("end_date"))
    if end_date and end_date < start_date:
        messages.error(request, "End date cannot be before start date.")
        return redirect(request.POST.get("next") or "dashboard")

    flow = request.POST.get("flow", "medium")
    if flow not in dict(FLOW_CHOICES):
        flow = "medium"
    notes = (request.POST.get("notes") or "").strip()

    existing = CycleEntry.objects.filter(user=request.user, start_date=start_date).first()
    if existing:
        existing.end_date = end_date
        existing.flow = flow
        existing.notes = notes
        existing.save()
        messages.success(request, f"Updated period entry for {start_date.strftime('%b %d, %Y')}.")
    else:
        CycleEntry.objects.create(
            user=request.user,
            start_date=start_date,
            end_date=end_date,
            flow=flow,
            notes=notes,
        )
        messages.success(request, f"Logged period starting {start_date.strftime('%b %d, %Y')}.")

    return redirect(request.POST.get("next") or "dashboard")


@login_required
@require_POST
def daily_checkin_view(request):
    log_date = _parse_date(request.POST.get("date")) or timezone.localdate()
    flow = request.POST.get("flow") or None
    if flow and flow not in dict(FLOW_CHOICES):
        flow = None
    mood = request.POST.get("mood") or None
    if mood and mood not in dict(MOOD_CHOICES):
        mood = None
    energy_level = _parse_int(request.POST.get("energy_level"), 1, 5)
    raw_symptoms = request.POST.getlist("symptoms")
    clean_symptoms = sorted({s for s in raw_symptoms if s in VALID_SYMPTOMS})

    DailyLog.objects.update_or_create(
        user=request.user,
        date=log_date,
        defaults={
            "flow": flow,
            "mood": mood,
            "symptoms": clean_symptoms,
            "energy_level": energy_level,
        },
    )
    messages.success(request, f"Daily check-in saved for {log_date.strftime('%b %d')}.")
    return redirect(request.POST.get("next") or "dashboard")


def _build_calendar_month(year: int, month: int, cycles: list[CycleEntry], analytics: dict, today: date) -> dict:
    cal = calendar.Calendar(firstweekday=6)  # Sunday start
    weeks = []

    logged_period_days: set[date] = set()
    for c in cycles:
        end_d = c.end_date or (c.start_date + timedelta(days=max((c.period_length or 5) - 1, 0)))
        cur = c.start_date
        while cur <= end_d:
            logged_period_days.add(cur)
            cur += timedelta(days=1)

    predicted_days: set[date] = set()
    forecast = analytics["forecast"]
    if forecast["ready"] and forecast["next_period_start"] and forecast["next_period_end"]:
        cur = forecast["next_period_start"]
        while cur <= forecast["next_period_end"]:
            predicted_days.add(cur)
            cur += timedelta(days=1)

    ovulation_days: set[date] = set()
    ov = analytics["ovulation_window"]
    if ov:
        cur = ov["start"]
        while cur <= ov["end"]:
            ovulation_days.add(cur)
            cur += timedelta(days=1)

    for week in cal.monthdatescalendar(year, month):
        row = []
        for d in week:
            status = ""
            if d in logged_period_days:
                status = "logged"
            elif d in predicted_days:
                status = "predicted"
            elif d in ovulation_days:
                status = "ovulation"
            row.append({
                "date": d,
                "day": d.day,
                "in_month": d.month == month,
                "is_today": d == today,
                "status": status,
            })
        weeks.append(row)

    first_of_month = date(year, month, 1)
    prev_month = first_of_month - timedelta(days=1)
    next_month = (first_of_month + timedelta(days=32)).replace(day=1)

    return {
        "year": year,
        "month": month,
        "month_name": first_of_month.strftime("%B %Y"),
        "prev_year": prev_month.year,
        "prev_month": prev_month.month,
        "next_year": next_month.year,
        "next_month": next_month.month,
        "weeks": weeks,
    }


@login_required
def history_view(request):
    profile = _get_or_create_profile(request.user)
    today = timezone.localdate()

    year = _parse_int(request.GET.get("year"), 2000, 2100) or today.year
    month = _parse_int(request.GET.get("month"), 1, 12) or today.month

    cycles_qs = CycleEntry.objects.filter(user=request.user).order_by("-start_date", "-id")
    cycles_list = list(cycles_qs)
    logs_qs = DailyLog.objects.filter(user=request.user).order_by("-date", "-id")

    analytics = build_dashboard_analytics(
        cycles=_serialize_cycles(cycles_list),
        daily_logs=_serialize_logs(logs_qs),
        mode=profile.tracking_mode,
        today=today,
    )
    cal_data = _build_calendar_month(year, month, cycles_list, analytics, today)

    return render(
        request,
        "history.html",
        {
            "profile": profile,
            "cycles": cycles_list,
            "recent_logs": logs_qs[:14],
            "analytics": analytics,
            "calendar": cal_data,
            "flow_choices": FLOW_CHOICES,
            "mode_choices": TRACKING_MODE_CHOICES,
            "bulk_rows": range(5),
            "today_iso": today.isoformat(),
        },
    )


@login_required
@require_POST
def edit_cycle_view(request, pk: int):
    entry = get_object_or_404(CycleEntry, pk=pk, user=request.user)
    start_date = _parse_date(request.POST.get("start_date"))
    end_date = _parse_date(request.POST.get("end_date"))
    if not start_date:
        messages.error(request, "Start date is required.")
        return redirect("history")
    if end_date and end_date < start_date:
        messages.error(request, "End date cannot be before start date.")
        return redirect("history")

    flow = request.POST.get("flow", entry.flow)
    if flow not in dict(FLOW_CHOICES):
        flow = entry.flow

    entry.start_date = start_date
    entry.end_date = end_date
    entry.flow = flow
    entry.notes = (request.POST.get("notes") or "").strip()
    entry.save()
    messages.success(request, "Cycle entry updated.")
    return redirect("history")


@login_required
@require_POST
def delete_cycle_view(request, pk: int):
    entry = get_object_or_404(CycleEntry, pk=pk, user=request.user)
    entry.delete()
    messages.success(request, "Cycle entry deleted.")
    return redirect("history")


@login_required
@require_POST
def bulk_cycles_view(request):
    starts = request.POST.getlist("bulk_start")
    ends = request.POST.getlist("bulk_end")
    flows = request.POST.getlist("bulk_flow")
    added = 0
    for idx, raw_start in enumerate(starts):
        s_date = _parse_date(raw_start)
        if not s_date:
            continue
        e_date = _parse_date(ends[idx]) if idx < len(ends) else None
        if e_date and e_date < s_date:
            e_date = None
        flow_val = flows[idx] if idx < len(flows) and flows[idx] in dict(FLOW_CHOICES) else "medium"
        if not CycleEntry.objects.filter(user=request.user, start_date=s_date).exists():
            CycleEntry.objects.create(
                user=request.user,
                start_date=s_date,
                end_date=e_date,
                flow=flow_val,
            )
            added += 1

    if added:
        messages.success(request, f"Added {added} past period{'s' if added != 1 else ''}.")
    else:
        messages.info(request, "No new period dates were added.")
    return redirect("history")


@login_required
@require_POST
def update_profile_view(request):
    profile = _get_or_create_profile(request.user)
    display_name = (request.POST.get("display_name") or "").strip()
    age = _parse_int(request.POST.get("age"), 10, 100)
    height_cm = _parse_float(request.POST.get("height_cm"), 80, 250)
    mode = request.POST.get("tracking_mode", profile.tracking_mode)
    if mode not in ("standard", "perimenopause"):
        mode = "standard"

    if display_name:
        profile.display_name = display_name[:100]
    profile.age = age
    profile.height_cm = height_cm
    profile.tracking_mode = mode
    profile.save()
    messages.success(request, "Profile updated.")
    return redirect("history")


@login_required
def export_csv_view(request):
    response = HttpResponse(content_type="text/csv")
    response["Content-Disposition"] = 'attachment; filename="popflo_export.csv"'
    writer = csv.writer(response)
    writer.writerow(["record_type", "date", "end_date", "period_length", "flow", "mood", "energy_level", "symptoms", "notes"])

    for c in CycleEntry.objects.filter(user=request.user).order_by("start_date"):
        writer.writerow([
            "cycle",
            c.start_date.isoformat(),
            c.end_date.isoformat() if c.end_date else "",
            c.period_length,
            c.flow,
            "",
            "",
            "",
            c.notes,
        ])

    for log in DailyLog.objects.filter(user=request.user).order_by("date"):
        writer.writerow([
            "daily_log",
            log.date.isoformat(),
            "",
            "",
            log.flow or "",
            log.mood or "",
            log.energy_level or "",
            ",".join(log.clean_symptoms()),
            "",
        ])

    return response


def serviceworker_view(request):
    sw_path = Path(settings.BASE_DIR) / "static" / "serviceworker.js"
    return HttpResponse(sw_path.read_text(encoding="utf-8"), content_type="application/javascript")


def manifest_view(request):
    mf_path = Path(settings.BASE_DIR) / "static" / "manifest.json"
    return HttpResponse(mf_path.read_text(encoding="utf-8"), content_type="application/manifest+json")
