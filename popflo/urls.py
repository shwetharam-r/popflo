from django.urls import path

from tracker import views

urlpatterns = [
    path("", views.dashboard_view, name="dashboard"),
    path("auth/", views.auth_view, name="auth"),
    path("logout/", views.logout_view, name="logout"),
    path("onboarding/", views.onboarding_view, name="onboarding"),
    path("history/", views.history_view, name="history"),
    path("log-period/", views.log_period_view, name="log_period"),
    path("daily-checkin/", views.daily_checkin_view, name="daily_checkin"),
    path("cycle/<int:pk>/edit/", views.edit_cycle_view, name="edit_cycle"),
    path("cycle/<int:pk>/delete/", views.delete_cycle_view, name="delete_cycle"),
    path("bulk-cycles/", views.bulk_cycles_view, name="bulk_cycles"),
    path("profile/", views.update_profile_view, name="update_profile"),
    path("export-csv/", views.export_csv_view, name="export_csv"),
    path("serviceworker.js", views.serviceworker_view, name="serviceworker"),
    path("manifest.json", views.manifest_view, name="manifest"),
]
