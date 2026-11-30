# MHT-CET College & Course Predictor 

**A Machine Learning-based Web Application to Predict Engineering Colleges and Courses using MHT-CET Admission Data.**

🌐 **Live Project:** https://cap-name-prediction-4.onrender.com/  
💻 **GitHub Repository:** https://github.com/MrudulaPatil7192/MHT_CET_College_Predictor

## 1. Project Overview

The **MHT-CET College & Course Predictor** is a machine learning project designed to help students explore possible engineering colleges and courses based on their MHT-CET admission details.

Choosing the right engineering college and course after the MHT-CET examination can be challenging. Students need to consider factors such as their merit number, percentile, gender, category, and seat type.

To make this process easier, I developed a web-based prediction system that uses historical CAP (Centralized Admission Process) data to predict suitable colleges and courses.

The application takes student details as input and provides predicted college and course recommendations.

## 2. Project Objectives

- Predict suitable engineering colleges based on MHT-CET admission details.
- Predict possible engineering courses for students.
- Make the college-selection process easier for students.
- Use historical admission data to identify patterns.
- Apply machine learning classification techniques to admission prediction.
- Build an easy-to-use web application for predictions.

## 3. Dataset Description

The project uses historical MHT-CET CAP admission data containing student admission details and allotment information.

The dataset includes the following important fields:

| Feature | Description |
|---|---|
| Merit Number | Student's admission merit number |
| MHT-CET Percentile | Student's MHT-CET percentile |
| Gender | Gender category |
| Category | Student's admission category |
| Seat Alloted | Allotted seat information |
| Institute Name | Name of the allotted engineering college |
| Course Name | Name of the allotted engineering course |

The dataset contains approximately 108,299 records and 7 columns, based on the dataset details used during project development.

**Target Variables:**
- Institute Name – for college prediction.
- Course Name – for course prediction.

*Note: Historical allotment records represent previous admission outcomes. Predictions are recommendations based on learned patterns, not guaranteed future CAP allotments.*

## 4. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning model development |
| Random Forest Classifier | College and course classification |
| Pickle | Saving trained machine learning models |
| Render / Web Application Framework | Application interface |

## 5. Machine Learning Algorithm

### Random Forest Classifier 🌳

I used the **Random Forest Classification algorithm** to build the prediction models.

Random Forest is a supervised machine learning algorithm that uses multiple decision trees to make predictions. Each decision tree produces a prediction, and the final classification is selected through majority voting.

Instead of depending on a single decision tree, Random Forest combines multiple trees to improve prediction stability and reduce overfitting.

**Why Random Forest Classifier?**

- Handles classification problems effectively.
- Can work with numerical and categorical input features after suitable preprocessing.
- Combines multiple decision trees.
- Helps reduce overfitting compared with a single decision tree.
- Can provide feature importance information.

### How Random Forest Works

1. Multiple samples are created from the training dataset.
2. Different decision trees are trained using these samples.
3. Each tree makes its own prediction.
4. The predictions are combined.
5. The class receiving the majority of votes becomes the final prediction.

### Models Developed

The project includes two saved model files:

**1. College Prediction Model**
- Model file: `Clgname_model (2).pkl`
- Purpose: Predicts the engineering institute name.

**2. Course Prediction Model**
- Model file: `CourseName_model (2).pkl`
- Purpose: Predicts the engineering course name.

Both models are used for classification-based predictions.

## 6. Project Workflow

The project follows these main steps:

1. **Data Collection:** Collected historical MHT-CET CAP admission data.
2. **Data Preprocessing:** Prepared the data for machine learning.
3. **Feature Selection:** Identified relevant admission-related input features.
4. **Data Encoding:** Converted categorical information into a suitable numerical format where required.
5. **Model Training:** Trained Random Forest Classification models.
6. **Model Saving:** Saved the trained models using Pickle.
7. **Web Application Development:** Connected the saved models to the application.
8. **Prediction:** Accepted student details and generated college and course predictions.

## 7. Application Features

- Simple and user-friendly interface.
- Student admission details as input.
- College name prediction.
- Course name prediction.
- Top 10 college/course recommendations.
- Ranked prediction results.
- Feature importance visualization.
- Interactive prediction experience.

## 8. Project Structure

The repository currently contains the following main files:

```text
MHT_CET_College_Predictor/
│
├── app.py
│
├── Clgname_model (2).pkl
│
├── CourseName_model (2).pkl
│
├── requirements.txt
│
└── README.md
```

**File descriptions:**

- `app.py` – Main application code that handles user input and predictions.
- `Clgname_model (2).pkl` – Saved college prediction model.
- `CourseName_model (2).pkl` – Saved course prediction model.
- `requirements.txt` – Contains the Python libraries required to run the project.
- `README.md` – Project documentation.

## 9. Live Application

Try the deployed application here:

👉 https://cap-name-prediction-4.onrender.com/

Users can enter their admission details and explore predicted college and course recommendations.

## 10. How to Run the Project Locally

**Step 1: Clone the repository**

```bash
git clone https://github.com/MrudulaPatil7192/MHT_CET_College_Predictor.git
```

**Step 2: Open the project folder**

```bash
cd MHT_CET_College_Predictor
```

**Step 3: Install the required libraries**

```bash
pip install -r requirements.txt
```

**Step 4: Run the application**

```bash
python app.py
```

Use the local URL displayed in the terminal to open the application.

*The run command depends on the framework used in `app.py`. If the project uses Streamlit, use `streamlit run app.py` instead.*

## 11. Application Screenshots

<img width="1832" height="950" alt="Screenshot 2026-11-30 162655" src="https://github.com/user-attachments/assets/22aae6cd-a007-4adb-86ca-cfd92e458808" />
<img width="1821" height="954" alt="Screenshot 2026-11-30 162711" src="https://github.com/user-attachments/assets/7d1b49ec-34ae-418e-b8d8-b76e59c54133" />


## 12. Learning Outcomes

Through this project, I gained practical experience in:

- Understanding and working with real-world admission datasets.
- Data preprocessing and feature selection.
- Applying supervised machine learning.
- Implementing Random Forest Classification.
- Saving and loading trained machine learning models.
- Connecting machine learning models to a web application.
- Understanding how data-driven predictions can support student decisions.

## 13. Future Enhancements

- Improve prediction performance through model tuning.
- Add more historical CAP admission datasets.
- Include additional admission rounds and seat types.
- Improve the recommendation system.
- Add model evaluation reports and visualizations.
- Make predictions more informative with confidence and ranking explanations.

## 14. Disclaimer

This application provides predictions based on historical MHT-CET CAP admission data. Actual college and course allotment depends on current-year cutoffs, seat availability, reservation rules, preferences, and official admission procedures.

The predictions are for guidance and educational purposes only. 

---

🌐 **Live Project:** https://cap-name-prediction-4.onrender.com/  
💻 **GitHub Repository:** https://github.com/MrudulaPatil7192/MHT_CET_College_Predictor

Machine Learning | Python | Data Science | Random Forest Classification
