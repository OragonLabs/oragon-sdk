from oragon import Oragon, user

TEAMS = {"BILLING": "payments, charges, refunds", "TECHNICAL": "crashes, errors", "ACCOUNT": "login, password"}
MESSAGES = ["I was charged twice this month.", "The app crashes when I open settings.",
            "I forgot my password.", "What's your favourite football team?"]

with Oragon(model="qwen2.5-0.5b") as client:
    for message in MESSAGES:
        decision = client.chat.generate(messages=[user(f"Which team handles this? {message}")],
                                        response_format={"type": "choice", "choices": TEAMS})
        team = decision.choice if decision.matched else "a person"
        print(f"{team:10} <- {message}")
