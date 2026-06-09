# 🧠 AI-Powered Mental Health Screening System

An AI-based web application that combines **Natural Language Processing (NLP)** and the **PHQ-9 Depression Assessment** to provide preliminary mental health screening results.

> ⚠️ This tool is intended for educational and research purposes only and should not replace professional medical advice.

---

## 🌐 Live Demo

https://ai-mental-health-screening-system.onrender.com

---

## 📌 Features

- 🤖 AI-based mental health screening using Logistic Regression
- 📝 Text analysis of user thoughts and feelings
- 📊 Confidence score for AI predictions
- 🩺 Integrated PHQ-9 Depression Assessment
- 📄 Combined final report generation
- 🌍 Deployed online using Render
- 📱 Responsive user interface using Bootstrap

---

## 🛠️ Technologies Used

### Backend
- Python
- Flask

### Machine Learning
- Scikit-learn
- Logistic Regression
- CountVectorizer / TF-IDF Vectorizer
- Label Encoder

### Frontend
- HTML
- Bootstrap 5
- Bootstrap Icons

### Deployment
- Git
- GitHub
- Render
- Gunicorn

---

## 📷 Screenshots

### Home Page
_Add a screenshot here_

### AI Screening Results
_Add a screenshot here_

### PHQ-9 Assessment
_Add a screenshot here_

### Final Report
_Add a screenshot here_

---

## 🚀 Installation and Setup

### Clone the repository

```bash
git clone https://github.com/anuragsingh-code/AI-Mental-Health-Screening-System.git
cd AI-Mental-Health-Screening-System
```

### Create a virtual environment

```bash
python -m venv venv
```

Activate it:

#### Windows

```bash
venv\Scripts\activate
```

#### Linux / macOS

```bash
source venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the application

```bash
python app.py
```

Open your browser and visit:

```text
http://127.0.0.1:5000
```

---

## 📁 Project Structure

```
AI-Mental-Health-Screening-System/
│
├── app.py
├── requirements.txt
├── Procfile
│
├── models/
│   ├── model.pkl
│   ├── vectorizer.pkl
│   └── label_encoder.pkl
│
├── templates/
│   ├── index.html
│   ├── phq9.html
│   └── report.html
│
├── screenshots/
│
└── README.md
```

---

## 📋 Workflow

1. User enters their thoughts.
2. NLP preprocessing converts text into numerical features.
3. Logistic Regression predicts the mental health category.
4. Confidence score is displayed.
5. User completes the PHQ-9 assessment.
6. A final report combines both screening methods.

---

## 🔮 Future Improvements

- PDF report download
- Interactive visualizations
- User authentication system
- Database integration
- Advanced NLP models (SVM, BERT)
- Email report functionality

---

## 👨‍💻 Author

**Anurag Singh**

GitHub: https://github.com/anuragsingh-code

---

## 📜 License

This project is developed for educational and research purposes.
