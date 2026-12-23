"""One portrait from a RunComfy Serverless deployment of pet_portrait_v6. Only needs Python.

    set RUNCOMFY_API_TOKEN=...            (Linux: export)
    python portrait.py DEPLOYMENT_ID PHOTO [--style oil_gouache|watercolor|impasto] [--background auto] [--out portrait.png] [--show]

PHOTO is a file or an https link. --show prints the request without sending it."""

import argparse
import base64
import json
import mimetypes
import os
import time
import urllib.request

API = "https://api.runcomfy.net/prod/v1/deployments"
STYLES = ("oil_gouache", "watercolor", "impasto")


def body(photo, style="oil_gouache", background="auto"):
    """The request: 1 = photo, 10 = find the pets, 12 = paint."""
    if not photo.startswith(("https://", "data:")):
        kind = mimetypes.guess_type(photo)[0] or "image/jpeg"
        with open(photo, "rb") as f:
            photo = f"data:{kind};base64,{base64.b64encode(f.read()).decode()}"
    return {"overrides": {"1": {"inputs": {"image": photo}}, "10": {"inputs": {"background": background}}, "12": {"inputs": {"style": style}}}}


def call(url, token, data=None):
    r = urllib.request.Request(url, data and json.dumps(data).encode(), {"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=120) as f:
        return json.load(f)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("deployment")
    a.add_argument("photo")
    a.add_argument("--style", choices=STYLES, default=STYLES[0])
    a.add_argument("--background", default="auto")
    a.add_argument("--out", default="portrait.png")
    a.add_argument("--show", action="store_true")
    a = a.parse_args()
    data = body(a.photo, a.style, a.background)
    if a.show:
        x = data["overrides"]["1"]["inputs"]
        x["image"] = x["image"][:60] + ("..." if len(x["image"]) > 60 else "")
        return print(json.dumps(data, indent=1))
    token = os.environ["RUNCOMFY_API_TOKEN"]
    url = f"{API}/{a.deployment}"
    job = f"{url}/requests/{call(url + '/inference', token, data)['request_id']}"
    for _ in range(240):  # the first request after a pause starts a machine: about 5 minutes
        state = call(job + "/status", token)["status"]
        if state not in ("in_queue", "in_progress"):
            break
        time.sleep(5)
    result = call(job + "/result", token)
    if state != "completed" or "20" not in (result.get("outputs") or {}):
        raise SystemExit(json.dumps(result, indent=1)[:3000])
    urllib.request.urlretrieve(result["outputs"]["20"]["images"][0]["url"], a.out)
    print(a.out)
    for node, name in (("23", "ok"), ("24", "report")):
        print(name + ":", json.dumps(result["outputs"].get(node))[:1500])


if __name__ == "__main__":
    main()
