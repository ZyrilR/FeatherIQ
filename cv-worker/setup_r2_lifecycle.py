"""
Opt-in helper to configure a 1-day expiration lifecycle rule on the `raw/` prefix
in Cloudflare R2 so abandoned or failed raw uploads are automatically cleaned up.

Defaults to --dry-run. Pass --apply to push the lifecycle configuration to R2.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import boto3
from botocore.exceptions import ClientError
from dotenv import load_dotenv

_BASE_DIR = Path(__file__).resolve().parent
for _env_path in (
    _BASE_DIR / ".env.local",
    _BASE_DIR.parent / ".env.local",
    _BASE_DIR / ".env",
    _BASE_DIR.parent / ".env",
):
    if _env_path.exists():
        load_dotenv(_env_path, override=False)
load_dotenv(override=False)

RULE_ID = "expire-raw-uploads-1d"
LIFECYCLE_CONFIG = {
    "Rules": [
        {
            "ID": RULE_ID,
            "Filter": {"Prefix": "raw/"},
            "Status": "Enabled",
            "Expiration": {"Days": 1},
        }
    ]
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect or apply a 1-day R2 lifecycle rule on raw/ uploads."
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Apply the lifecycle configuration to Cloudflare R2 (default is dry-run).",
    )
    args = parser.parse_args()

    bucket = os.environ["R2_BUCKET_NAME"]
    s3 = boto3.client(
        "s3",
        endpoint_url=f"https://{os.environ['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com",
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
        region_name="auto",
    )

    print(f"Bucket: {bucket}")
    try:
        current = s3.get_bucket_lifecycle_configuration(Bucket=bucket)
        print("Current lifecycle rules:")
        print(json.dumps(current.get("Rules", []), indent=2))
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "")
        if code in ("NoSuchLifecycleConfiguration", "NoSuchLifecyclePolicy"):
            print("Current lifecycle rules: (none)")
        elif code == "AccessDenied":
            print(
                "Current lifecycle rules: (cannot read — current R2 API token lacks Admin Read/Write permissions)"
            )
        else:
            raise

    print("\nTarget rule for raw/ (1-day expiration):")
    print(json.dumps(LIFECYCLE_CONFIG, indent=2))

    if not args.apply:
        print("\nDry-run mode: no changes applied. Re-run with --apply to save.")
        return

    s3.put_bucket_lifecycle_configuration(
        Bucket=bucket,
        LifecycleConfiguration=LIFECYCLE_CONFIG,
    )
    print(f"\nApplied lifecycle rule '{RULE_ID}' to bucket '{bucket}'.")


if __name__ == "__main__":
    main()
