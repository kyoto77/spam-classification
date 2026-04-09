from joblib import load


model = load('model/email_spam_classifier.joblib')


emails = [
    "Congratulations! You have won a free prize. Click here now!",
    "Hi Alex, can we reschedule our meeting for tomorrow at 3 PM?",
    "Limited time offer! Claim your bonus today.",
    "Please find the attached report for this week."
]


predictions = model.predict(emails)


for email, prediction in zip(emails, predictions):
    label = "Spam" if prediction == 1 else "Not Spam"
    print(f"Email: {email}")
    print(f"Prediction: {label}")

