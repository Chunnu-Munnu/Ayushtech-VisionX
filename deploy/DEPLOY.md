# Deploying PRAMANA

Two routes. Route A gives a permanent link and costs about US$9 for one month. Route B is free but
the link only works while the laptop is on and the app is running.

## Route A: Hugging Face Space (permanent link)

Hugging Face's documentation (checked 30 Nov 2026) says: "CPU Basic has no hourly cost, but
creating a new Space that runs on compute (Gradio or Docker) requires a paid plan." The paid plan
for one person is HF PRO at US$9 per month. The hardware itself (CPU Basic: 2 vCPU, 16 GB RAM,
50 GB disk) is free. One answer takes about one to two minutes on this hardware. A free-tier Space
goes to sleep after 48 hours without visitors and wakes up (in a few minutes) when someone opens it.

1. Build the Space folder on the laptop:
   ```
   cd pramana
   ..\.venv\Scripts\python.exe deploy\make_space.py
   ```
   This creates `deploy\hf_space\build\` (about 25 MB, no file over 10 MB, no model weights).
2. Go to https://huggingface.co and sign in (or sign up) as the team leader.
3. Subscribe to PRO: avatar (top right) > Settings > Billing > "Subscribe to PRO" (US$9/month,
   card payment). Cancel after the finale if you no longer need it.
4. Create an access token: Settings > Access Tokens > "Create new token" > type "Write" >
   name it `pramana-push` > Create. Copy it once; do not paste it into any file in the repository.
5. Create the Space: avatar > "New Space".
   * Owner: your account. Space name: `pramana-ayurparam`.
   * License: apache-2.0. SDK: **Gradio**. Template: Blank.
   * Hardware: **CPU basic (free)**. Visibility: **Public**.
   * Click "Create Space".
6. Push the folder (Git Bash, inside `deploy/hf_space/build`):
   ```
   git init -b main
   git add .
   git commit -m "PRAMANA Space"
   git remote add origin https://huggingface.co/spaces/<your-username>/pramana-ayurparam
   git push -u origin main
   ```
   When asked, the username is your Hugging Face username and the password is the token from
   step 4. (If the Space already has a README commit, run `git pull origin main --allow-unrelated-histories`
   first and keep our README when it asks.)
7. Watch the build: open the Space page > "Logs" tab. The build installs the requirements and
   downloads three models from `preload_from_hub` (AyurParam GGUF 1.8 GB). It takes about
   10 to 20 minutes the first time. When the log shows "Running on local URL", the app is up.
8. Test: click the first example ("Can fish be eaten together with milk?") > Ask. Wait one to two
   minutes. You should see an answer with citation chips, the safety panel and the passages.
9. The live link to submit is `https://huggingface.co/spaces/<your-username>/pramana-ayurparam`
   (or the direct app link `https://<your-username>-pramana-ayurparam.hf.space`).
10. Optional: in the Space README header, link the GitHub repository (Settings > "Linked repository"
    is not required; the repository URL is already in the report).

If the build fails: the most likely cause is a wheel download timeout; click "Factory rebuild" in
the Space settings. If the app starts but answers fail with an out-of-memory error, set the Space
variable `PRAMANA_THREADS=2` (Settings > Variables and secrets > New variable).

## Route B: free link from the laptop (temporary)

Use this for the submission only if Route A is not possible, and keep the laptop on, plugged in
and awake whenever judges might open the link. Mention in the submission text that the demo is
served from the team's machine.

Option B1, Gradio share link (no account):
```
cd "D:\SEM-5\IIT HACKS\01_AyushTech_AyurParam\pramana"
set PRAMANA_GGUF_PATH=D:\SEM-5\IIT HACKS\01_AyushTech_AyurParam\downloads\models\AyurParam-Q4_K_M.gguf
set PRAMANA_SHARE=1
..\.venv\Scripts\python.exe app.py
```
Gradio prints a `https://xxxx.gradio.live` link and its expiry (about one week). The first run
downloads a small tunnel helper from Hugging Face. The link changes every time the app restarts.

Option B2, Cloudflare quick tunnel (no account): install `cloudflared` from Cloudflare's official
download page, start the app normally (`..\.venv\Scripts\python.exe app.py`), then in a second
terminal run `cloudflared tunnel --url http://127.0.0.1:7860`. It prints a
`https://<random>.trycloudflare.com` link that lives while the command runs.

## Running locally (for the finale demo)

```
cd "D:\SEM-5\IIT HACKS\01_AyushTech_AyurParam\pramana"
set PRAMANA_GGUF_PATH=D:\SEM-5\IIT HACKS\01_AyushTech_AyurParam\downloads\models\AyurParam-Q4_K_M.gguf
set PRAMANA_THREADS=4
..\.venv\Scripts\python.exe app.py
```
Open http://127.0.0.1:7860. With a CUDA build of llama-cpp-python, `set PRAMANA_GPU_LAYERS=99`
puts the model on the GPU and cuts answer time to a few seconds per passage.
