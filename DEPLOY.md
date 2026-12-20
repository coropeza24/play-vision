# Putting Play Vision online

Three ways to host it. Both give you a public link to share. When hosted, every visitor gets a
private workspace with their own film library (kept in the page link), clips are capped at
10 minutes, and uploads at 300 MB.

| | Streamlit Community Cloud | Hugging Face Spaces |
|---|---|---|
| Cost | Free | PRO plan ($9/month); basic CPU server included, GPU about $0.40/hour while on |
| Speed | Small shared server: fine for the demo and tracking plays, slow on long video | Bigger CPU; add a GPU for real-time video |
| Needs | GitHub account | Hugging Face account with PRO |

Start with Streamlit Community Cloud (free). Move to Hugging Face if you want it faster.

## Step 1: put the code on GitHub (needed for Streamlit; nice for your resume either way)

1. Go to github.com, sign in, click **New repository**. Name it `play-vision`, make it **Public**, click **Create repository**.
2. On the new repo page click **uploading an existing file**.
3. Open the `nfl-play-vision-deploy` folder (the clean copy made for you, without your personal film or the
   big Python environment). Select everything inside it and drag it into the GitHub page.
4. Click **Commit changes**.

## Option A: Streamlit Community Cloud (free)

1. Go to share.streamlit.io and sign in with GitHub.
2. Click **Create app**, then **Deploy a public app from GitHub**.
3. Repository: `yourname/play-vision`, Branch: `main`, Main file: `app.py`.
4. Open **Advanced settings**: Python version **3.12**. In **Secrets**, paste:
   ```
   PV_HOSTED = "1"
   PV_MAX_CLIP_MINUTES = "5"
   ```
5. Click **Deploy**. The first build takes 5 to 10 minutes. You get a link like `play-vision.streamlit.app`.

## Option B: Hugging Face Spaces (PRO)

1. On huggingface.co, subscribe to **PRO** (Settings, Billing).
2. Click **New Space**. Name: `play-vision`. SDK: **Docker**, template **Blank**. Hardware: **CPU basic**.
3. In the Space, open **Files**, click **Add file**, **Upload files**, drag in everything from
   `nfl-play-vision-deploy`, and commit.
4. It builds from the `Dockerfile` (about 10 minutes). Your link: `huggingface.co/spaces/yourname/play-vision`.
5. For real-time video, Settings, Hardware, **T4 small**. It bills by the hour while running, so set a
   **sleep time** in Settings or switch back to CPU basic when you're not demoing.

## Option C: AWS Lightsail (about $12/month after free months and credits)

1. **Create an AWS account** at aws.amazon.com (card and phone needed). Pick the **Free plan**.
   Right away: Billing, Budgets, **Create budget**, monthly cost budget of **$5** with an email alert.
2. **Create the server:** open **Lightsail**, click **Create instance**.
   - Region: **Ohio (us-east-2)** or **N. Virginia (us-east-1)**
   - Platform **Linux/Unix**, blueprint **OS Only**, **Ubuntu 24.04 LTS**
   - Plan: **2 GB** ($12/month, first 3 months free on this size)
   - Name it `play-vision`, click **Create instance**
3. **Networking** (click the instance, then the Networking tab):
   - **Attach static IP** (free while attached), so the address never changes
   - Under IPv4 Firewall, **HTTP (port 80)** should be listed; add it if not
4. **Connect:** click **Connect using SSH**. A terminal opens in your browser. Paste these three lines
   (use your GitHub username):
   ```
   sudo apt-get update && sudo apt-get install -y git
   git clone https://github.com/YOUR-USERNAME/play-vision.git
   cd play-vision && bash deploy_aws.sh
   ```
   It sets everything up (about 10 to 15 minutes) and prints your link, like `http://3.14.15.92`.
5. **Updating later:** change the code on GitHub, connect again, run `cd play-vision && bash deploy_aws.sh`.

Visitors' film libraries are saved on the server's disk, so they survive restarts.
To stop paying: delete the instance **and** release the static IP (an unattached static IP is billed).

## Good to know

- **Storage resets** when the server restarts (both hosts), so visitors' libraries are temporary. That's
  fine for a demo. Persistent storage or a database is the upgrade path.
- **Workspace links are not logins.** Anyone with a workspace link can open it. Real accounts would mean
  adding sign-in (for example Streamlit's built-in login with Google).
- **YouTube links fail more often from cloud servers.** Uploads, Dropbox and Google Drive links work.
- **NFL tracking data:** visitors can upload Big Data Bowl CSVs on the NFL tracking data tab. Don't put the
  Kaggle files in your public repo: the competition rules limit sharing the data.
- To change hosted limits: `PV_MAX_CLIP_MINUTES` (Streamlit secrets or the Dockerfile) and
  `STREAMLIT_SERVER_MAX_UPLOAD_SIZE` (MB, Dockerfile) or `maxUploadSize` in `.streamlit/config.toml`.
