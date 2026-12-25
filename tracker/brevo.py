import json
import os
import urllib.error
import urllib.request


def send_otp_email(to_email, code):
    data = {
        "sender": {"name": "PopFlo", "email": os.environ["BREVO_SENDER_EMAIL"]},
        "to": [{"email": to_email}],
        "subject": "Your PopFlo One-Time Login Code",
        "textContent": f"Your PopFlo code is: {code}\nIt expires in 5 minutes.",
    }
    req = urllib.request.Request(
        "https://api.brevo.com/v3/smtp/email",
        data=json.dumps(data).encode(),
        headers={
            "api-key": os.environ["BREVO_API_KEY"],
            "content-type": "application/json",
            "accept": "application/json",
        },
        method="POST",
    )
    try:
        urllib.request.urlopen(req, timeout=10)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"Brevo {e.code}: {e.read().decode()}")