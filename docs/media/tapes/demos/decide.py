from oragon import Oragon, user

TEAMS = {"BILLING": "payments, charges, refunds, invoices",
         "TECHNICAL": "crashes, errors, something in the app not working",
         "ACCOUNT": "login, password, email address, profile",
         "OTHER": "anything that is not a question about our product"}
MESSAGES = ["I was charged twice this month.", "The app crashes when I open settings.",
            "I forgot my password.", "What's your favourite football team?"]

with Oragon(model="phi-4-mini") as client:
    for message in MESSAGES:
        question = user(f"Which team should handle this support message?\n\n{message}")
        decision = client.chat.generate(messages=[question],
                                        response_format={"type": "choice", "choices": TEAMS})
        team = decision.choice if decision.matched and decision.choice != "OTHER" else "a person"
        print(f"{team:10} <- {message}")
