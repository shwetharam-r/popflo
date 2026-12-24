import hashlib
import hmac
import secrets
from datetime import timedelta

from django.conf import settings
from django.contrib.auth import get_user_model
from django.core.validators import MaxValueValidator, MinValueValidator
from django.db import models
from django.db.models.signals import post_save
from django.dispatch import receiver
from django.utils import timezone

User = get_user_model()

TRACKING_MODE_CHOICES = [
    ("standard", "Standard Cycle"),
    ("perimenopause", "Perimenopause"),
]

FLOW_CHOICES = [
    ("light", "Light"),
    ("medium", "Medium"),
    ("heavy", "Heavy"),
    ("spotting", "Spotting"),
]

MOOD_CHOICES = [
    ("happy", "Happy"),
    ("calm", "Calm"),
    ("anxious", "Anxious"),
    ("irritable", "Irritable"),
    ("low", "Low"),
    ("energetic", "Energetic"),
]

SYMPTOM_CHOICES = [
    ("cramps", "Cramps"),
    ("headache", "Headache"),
    ("bloating", "Bloating"),
    ("fatigue", "Fatigue"),
    ("acne", "Acne"),
    ("backache", "Backache"),
    ("cravings", "Cravings"),
    ("hot_flashes", "Hot Flashes"),
    ("night_sweats", "Night Sweats"),
    ("sleep_disruption", "Sleep Disruption"),
    ("joint_aches", "Joint Aches"),
]

SYMPTOM_LABEL_MAP = dict(SYMPTOM_CHOICES)
VALID_SYMPTOMS = {code for code, _ in SYMPTOM_CHOICES}


class UserProfile(models.Model):
    user = models.OneToOneField(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="profile",
    )
    display_name = models.CharField(max_length=100, blank=True)
    age = models.PositiveSmallIntegerField(
        null=True,
        blank=True,
        validators=[MinValueValidator(10), MaxValueValidator(100)],
    )
    height_cm = models.FloatField(
        null=True,
        blank=True,
        validators=[MinValueValidator(80), MaxValueValidator(250)],
    )
    tracking_mode = models.CharField(
        max_length=20,
        choices=TRACKING_MODE_CHOICES,
        default="standard",
    )
    onboarding_complete = models.BooleanField(default=False)

    def __str__(self):
        return f"{self.display_name or self.user.username} ({self.tracking_mode})"


class EmailOTP(models.Model):
    MAX_ATTEMPTS = 5
    EXPIRY_MINUTES = 5

    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="email_otps",
    )
    code_hash = models.CharField(max_length=128)
    created_at = models.DateTimeField(auto_now_add=True)
    expires_at = models.DateTimeField()
    attempts = models.PositiveSmallIntegerField(default=0)
    is_used = models.BooleanField(default=False)

    class Meta:
        ordering = ["-created_at"]

    @staticmethod
    def hash_code(code: str) -> str:
        secret = settings.SECRET_KEY.encode("utf-8")
        return hmac.new(secret, code.strip().encode("utf-8"), hashlib.sha256).hexdigest()

    @classmethod
    def issue_for_user(cls, user):
        """Invalidate prior unused OTPs and generate a fresh 6-digit code."""
        cls.objects.filter(user=user, is_used=False).update(is_used=True)
        code = f"{secrets.randbelow(1_000_000):06d}"
        otp = cls.objects.create(
            user=user,
            code_hash=cls.hash_code(code),
            expires_at=timezone.now() + timedelta(minutes=cls.EXPIRY_MINUTES),
            attempts=0,
            is_used=False,
        )
        return otp, code

    def is_expired(self) -> bool:
        return timezone.now() >= self.expires_at

    def is_locked(self) -> bool:
        return self.attempts >= self.MAX_ATTEMPTS

    def verify(self, submitted_code: str) -> tuple[bool, str]:
        if self.is_used:
            return False, "This code has already been used. Please request a new one."
        if self.is_expired():
            self.is_used = True
            self.save(update_fields=["is_used"])
            return False, "This code has expired. Please request a new one."
        if self.is_locked():
            return False, "Too many incorrect attempts. Please request a new code."

        self.attempts += 1
        candidate_hash = self.hash_code(submitted_code)
        if hmac.compare_digest(self.code_hash, candidate_hash):
            self.is_used = True
            self.save(update_fields=["attempts", "is_used"])
            return True, "Code verified."

        if self.attempts >= self.MAX_ATTEMPTS:
            self.is_used = True
            self.save(update_fields=["attempts", "is_used"])
            return False, "Maximum attempts reached. This code is now locked; request a new one."

        self.save(update_fields=["attempts"])
        remaining = self.MAX_ATTEMPTS - self.attempts
        return False, f"Invalid code. {remaining} attempt{'s' if remaining != 1 else ''} remaining."

    def __str__(self):
        return f"OTP for {self.user.username} (used={self.is_used}, attempts={self.attempts})"


class CycleEntry(models.Model):
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="cycles",
    )
    start_date = models.DateField()
    end_date = models.DateField(null=True, blank=True)
    period_length = models.PositiveSmallIntegerField(default=5)
    flow = models.CharField(max_length=16, choices=FLOW_CHOICES, default="medium")
    notes = models.TextField(blank=True)

    class Meta:
        ordering = ["-start_date", "-id"]

    def save(self, *args, **kwargs):
        if self.end_date and self.start_date:
            delta = (self.end_date - self.start_date).days + 1
            if delta >= 1:
                self.period_length = min(delta, 30)
            else:
                self.end_date = None
                self.period_length = self.period_length or 5
        elif not self.period_length:
            self.period_length = 5
        super().save(*args, **kwargs)

    def __str__(self):
        return f"{self.user.username}: {self.start_date} ({self.period_length}d)"


class DailyLog(models.Model):
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="daily_logs",
    )
    date = models.DateField()
    flow = models.CharField(max_length=16, choices=FLOW_CHOICES, null=True, blank=True)
    mood = models.CharField(max_length=16, choices=MOOD_CHOICES, null=True, blank=True)
    symptoms = models.JSONField(default=list, blank=True)
    energy_level = models.PositiveSmallIntegerField(
        null=True,
        blank=True,
        validators=[MinValueValidator(1), MaxValueValidator(5)],
    )

    class Meta:
        ordering = ["-date", "-id"]
        constraints = [
            models.UniqueConstraint(fields=["user", "date"], name="unique_daily_log_per_user_date"),
        ]

    def clean_symptoms(self):
        if not isinstance(self.symptoms, list):
            return []
        return [s for s in self.symptoms if s in VALID_SYMPTOMS]

    def __str__(self):
        return f"{self.user.username}: {self.date}"


@receiver(post_save, sender=User)
def create_user_profile(sender, instance, created, **kwargs):
    if created:
        UserProfile.objects.get_or_create(
            user=instance,
            defaults={"display_name": instance.first_name or instance.username},
        )
