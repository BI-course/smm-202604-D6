# Lab Submission Instructions

## Student Details and Individual Member Contributions

**Name of the team on GitHub Classroom:**

**Member 1:**

| **Details**                                                                                                                           | **Comment**                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
|:--------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Student ID**                                                                                                                        | 166907                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| **Name**                                                                                                                              | Ryan Kimutai                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| **What part of the lab did you personally<br/>contribute to (provide a link to the<br/>branch(es)), and what did you learn from it?** | I personally contributed to the core Flask REST API implementation in api.py. Configured the 4 model endpoints (/predict/regression, /predict/classification, /predict/clustering, /recommend), implemented global model loading from disk at startup, and wrote endpoint input validation. Branch: https://github.com/[org]/[repo]/tree/feature/flask-api-endpoints. Learned REST API design for ML, model artifact deserialization with joblib, and structuring JSON responses for machine learning inference. |

**Member 2:**

| **Details**                                                                                                                           | **Comment**                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
|:--------------------------------------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Student ID**                                                                                                                        | 169205                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| **Name**                                                                                                                              | Marvin    Cheruiyot                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| **What part of the lab did you personally<br/>contribute to (provide a link to the<br/>branch(es)), and what did you learn from it?** | I personally worked on the DevOps and Cloud Deployment part of the lab. I was responsible for creating the Dockerfile for the Flask application, configuring Gunicorn to run the API, setting up Nginx as a reverse proxy, and configuring Docker Compose to manage the containers. I also prepared the application for deployment on Render and tested the API using Postman to confirm that it could process prediction requests successfully<br/>Branch link:feature/docker-nginx-render.<br/> I learned how to use Docker, Gunicorn, Nginx and Docker Compose to containerize and manage a Flask API. I also gained practical experience deploying applications to Render, testing API endpoints using Postman, and troubleshooting deployment issues.<br/> |

**Member 3:**

| **Details**                                                                                                                           | **Comment** |
|:--------------------------------------------------------------------------------------------------------------------------------------|:------------|
| **Student ID**                                                                                                                        | 161061 |
| **Name**                                                                                                                              | Nicole Muraguri |
| **What part of the lab did you personally<br/>contribute to (provide a link to the<br/>branch(es)), and what did you learn from it?** | **Branch:** [feature/frontend-ui-validation](https://github.com/BI-course/smm-202604-D6/tree/feature/frontend-ui-validation)<br/><br/>**Contribution:** Built the web frontend (vanilla HTML, CSS and JavaScript) in `frontend/`, with one page per model (revenue regressor, credit risk classifier, customer segmenter and product recommender). Added client-side validation (`validation.js`) that catches blank inputs, out-of-range values and non-numeric or non-whole-number entries and shows visible error messages before any request is sent. Added `config.js` so the Render API URL is set in one place, and connected the pages to the Render API using `fetch()` with async/await. Improved error handling for server errors, timeouts and unreachable servers, and displayed the returned JSON predictions dynamically on each page. Tested every page with blank, negative, out-of-range and valid inputs, and confirmed valid inputs return predictions from the Render API.<br/><br/>**What I learned:** Validating input in the browser stops bad data (like a blank field turning into `null`) from reaching the model, and gives users clear feedback. Browsers block requests from unapproved origins (CORS), so the frontend has to be opened from an address the API allows. Free hosting on Render goes to sleep, so the first request can be slow and the page needs a long timeout and a friendly message. |

**Member 4:**

| **Details**                                                                                                                           | **Comment**         |
|:--------------------------------------------------------------------------------------------------------------------------------------|:--------------------|
| **Student ID**                                                                                                                        | 168871              |
| **Name**                                                                                                                              | joshua were owuonda |
| **What part of the lab did you personally<br/>contribute to (provide a link to the<br/>branch(es)), and what did you learn from it?** |     **Branch:** [feature/huggingface-streamlit-spaces](https://github.com/BI-course/smm-202604-D6/tree/feature/huggingface-streamlit-spaces)<br/><br/>**Contribution:** Built a multi-tab Gradio app (`huggingface-spaces-using-gradio/app.py`) and a multi-tab Streamlit app (`streamlit-sharing-using-streamlit/app.py`), one tab per model (regression, classification, clustering, recommender), loading the same four artifacts from `model/`. Deployed the Streamlit app on Streamlit Community Cloud. Verified that Gradio, Streamlit, the local API and the Render API return identical outputs for the same inputs. The Gradio app was tested locally but not published, because Hugging Face marked the Gradio SDK as paid for our account (under 30 days old); on the lecturer's advice we used Streamlit.<br/><br/>**What I learned:** Pickled models only load reliably when library versions match training, so I pinned scikit-learn and joblib. Dropdown values must match the exact categories the encoders were fitted on, and missing values must be passed as NaN rather than 0 so the apps and the API agree. Free hosting tiers change their rules, so platform limits should be checked early.                  |

**Member 5:**

| **Details**                                                                                                                           | **Comment** |
|:--------------------------------------------------------------------------------------------------------------------------------------|:------------|
| **Student ID**                                                                                                                        |             |
| **Name**                                                                                                                              |             |
| **What part of the lab did you personally<br/>contribute to (provide a link to the<br/>branch(es)), and what did you learn from it?** |             |

## Chosen Level of Difficulty

**Specify the chosen level of difficulty** (baseline, intermediate, or advanced):

## Video Demonstration

Submit the link to a short video (**not more than 10 minutes**) demonstrating your complete solution at whichever difficulty level you chose. Please ensure that the lecturer has rights to view the video.

At minimum, the video must show, in one continuous walkthrough:

1. `api.py` running **locally**, with a live request/response against each model endpoint you implemented.
2. If you attempted the Intermediate or Advanced tier: the same API running inside its **Gunicorn + Nginx Docker container**, reached through the reverse proxy, not the Flask development server.
3. If you attempted the Advanced tier: your **Hugging Face Space** and your **Streamlit Community Cloud app**, each opened live in a browser, with at least one prediction made on each tab, and your **Render**-hosted API answering a request from Postman or `curl`.

**Why this matters for grading:** free-tier public deployments are not guaranteed to still exist by the time this is graded. The video is treated as the authoritative record of what was actually working at submission time; a broken link at grading time is not penalized if the video clearly shows that deployment working.

Note that you are required to submit the link to the video and NOT the video itself. The video should NOT be uploaded to your repository—that would be a misuse of GitHub.

**Link to the video:**

## Public URLs

Fill in only the rows that apply to your chosen difficulty level (see Part C below). Leave a row blank if your tier does not require that deployment target.

| **Deployment target**                             | **URL** |
|:--------------------------------------------------|:--------|
| Render (the full `api.py`, all endpoints)         |         |
| Hugging Face Space (Gradio, one tab per model)    | Not deployed: Gradio SDK is paid-only on our account (see Member 4 comment). Gradio app is in the repo and tested locally.        |
| Streamlit Community Cloud app (one tab per model) |   https://smm-202604-d6-9csuz2jpvxgchqmdfa4euj.streamlit.app/      |

---

## Scenario

Across earlier labs, **your group** was assigned its own dataset and trained your own models for four distinct tasks:

1. A **regression** task
2. A **classification** task
3. A **k-Means clustering** task
4. An **Apriori association-rule mining** task

Different groups worked with different datasets and, in some cases, different algorithms for each task -- there is no single shared reference repository or model list for the whole class. Wherever this document refers to "your regressor," "your classifier," "your clustering model," or "your recommender," it means **whichever model your own group already trained and saved for that task**, not a specific named algorithm.

You are now required to build a single Flask API (`api.py`) that serves **your own group's four models**, loaded from disk (never retrained inside `api.py`), and to demonstrate that API running correctly across a growing number of deployment surfaces depending on the difficulty tier you choose.

### Part A: Regression and Classification

- Locate the trained regression and classification model files your group produced and saved in your earlier labs on Regression and Classification.
- Update [api.py](api.py) to include end-points that load these two models from disk and serve predictions from them.

### Part B: Clustering and Association Rule Mining

- Locate the trained clustering model and the association rules your group produced and saved in your earlier labs on Clustering and Association Rule Mining.
- Update [api.py](api.py) to include end-points that:
  - Load the clustering model from disk and predict which cluster a new client belongs to
  - Load the association rules from disk and recommend products based on them

**Note 1:** **`api.py` is NOT production-grade as it is.** It is only meant for demonstration purposes. Scalability and security must be taken into consideration before deploying an API in a production environment.

**Note 2:** Some students often treat the API as an afterthought, focusing only on training ML models. In practice, **the API is the product** -- it is how others interact with your model. The "hidden" learning here is that the delivery mechanism (API design, usability, error handling, and even documentation) often matters more to stakeholders in the industry than the models themselves.

### Part C: Deployment Breadth (Read Before Choosing Your Tier)

All three tiers below ask you to serve **the same four models** (your regressor, your classifier, your clustering model, your recommender) from **one, unmodified `api.py`**. The model files and the Flask routes do not change between tiers -- only how many different places that one working API is shown to run correctly.

**Baseline (Required):**

- Update `api.py` to serve **at least three of your four** models, loaded from disk.
- Run and demonstrate `api.py` **locally** with Flask's development server, with a successful request against each implemented endpoint.

**Intermediate (Recommended):**

- Update `api.py` to serve **all four** of your models, loaded from disk.
- Dockerize your Flask API using **Gunicorn**, and place it behind an **Nginx** reverse proxy (see the reverse-proxy lab notes for the full Docker Compose setup).
- Deploy the same, unmodified `api.py` to **Render**, and demonstrate a real request against it from outside your own machine (cURL or Postman).

**Advanced (Optional):**

- Everything required for Intermediate, plus:
  - Create a web page (or pages) using Basic HTML, CSS, and Vanilla JavaScript that demonstrates the use of the API
  - Implement basic error handling (e.g., missing inputs)
  - Build **one Gradio app with a tab per model** (all four of your models) and publish it as a **Hugging Face Space**
  - Build **one Streamlit app with a tab per model**, covering the same four models, and publish it on **Streamlit Community Cloud**
  - All deployment targets -- local, Dockerized/Nginx, Render, Hugging Face, and Streamlit -- must serve models loaded **from the same trained artifacts**; retraining different models per platform does not satisfy this requirement

Why this is production-relevant beyond the model itself:

- **Portability:** the same container image and the same trained artifacts run unmodified on your laptop, inside Docker, and on a managed cloud host.
- **Consistency:** no "but it works on my machine" gap between what you demo locally and what a domain expert sees on a public URL.
- **Separation of concerns:** a REST API (Render), a no-code demo UI (Hugging Face/Streamlit), and your own frontend (the Advanced-tier HTML pages) are three different ways of exposing the *same* underlying models to three different kinds of user -- a developer integrating your API, a non-technical domain expert validating it, and an end customer.

---

## Marking Guide

Refer to the marking guide available here: [lab_submission_marking_guide.md](lab_submission_marking_guide.md)