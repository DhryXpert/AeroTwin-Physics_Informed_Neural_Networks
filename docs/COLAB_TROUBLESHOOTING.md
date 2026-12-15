# AeroTwin — Google Colab Authentication Troubleshooting

> **Observed Errors:**
> - `from google.colab import drive; drive.mount("/content/drive")` → `MessageError: Error: credential propagation was unsuccessful`
> - `from google.colab import auth; auth.authenticate_user()` → traceback referencing `https://localhost:8080/`

---

## 1. Root Cause Analysis

1. **Why `localhost:8080` appears on a Google-hosted runtime:**  
   In Google-hosted Colab runtimes, Colab runs an internal OAuth relay inside the container on `localhost:8080`. A browser popup authenticates with Google and sends the OAuth token back through Colab's Service Worker / Jupyter RPC channel to that internal relay. Seeing `localhost:8080` in the traceback **does not** mean you are on a local runtime.
2. **Why `credential propagation was unsuccessful` happens:**  
   The browser failed to pass the OAuth credential across the cross-origin frame/RPC channel to the Colab VM. Common causes:
   - **Third-party cookies / cross-site storage blocked** (Incognito/Private mode, Brave Shields, Firefox Enhanced Tracking Protection, Safari ITP, or strict Chrome cookie settings).
   - **Ad/script blockers** blocking `accounts.google.com` or `colab.research.google.com` RPC frames.
   - **Google Workspace / institutional account policies** restricting third-party OAuth scopes or Drive mounting in Colab.
   - **Popup blocked or closed prematurely** during sign-in.
   - **Transient Colab authentication service outage.**

---

## 2. Safe Diagnostic & Recovery Steps

1. **Do not retry `drive.mount` or `auth.authenticate_user()` in a loop.** Repeatedly calling them cannot fix a blocked browser-to-VM RPC channel.
2. **Browser checks (if you want Mode A Drive Mount):**
   - Use a standard (non-incognito) Chrome profile.
   - Allow third-party cookies for `colab.research.google.com` and `accounts.google.com`.
   - Temporarily disable script/ad blockers on Colab.
   - Retry **once** by setting `ATTEMPT_DRIVE_MOUNT = True` in `01_AeroTwin_Environment_Setup.ipynb`.
3. **If authentication remains unavailable (Recommended Immediate Path):**  
   AeroTwin's `StorageManager` automatically switches to **Mode C (`/content/AeroTwin_Artifacts/`)**.
   - All checkpoints, optimizer states, CSV logs, plots, and exported model bundles are saved atomically on the Colab VM.
   - At the end of your session, run `07_AeroTwin_Model_Export.ipynb` to generate a SHA-256 verified ZIP archive and download it via `google.colab.files.download`.
   - Upload the ZIP manually to Google Drive in your browser, and restore it in future sessions with `storage.restore_zip_backup(...)`.

---

## 3. Important Honesty & Security Note

No Python library or script can bypass Google's OAuth consent or browser credential propagation restrictions. Never paste raw OAuth tokens, cookies, passwords, or service-account keys into notebooks or commit them to Git.
