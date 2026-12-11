"""Route support messages to one of your labels, and send the rest to a person.

    pip install oragon
    python examples/03-decisions/classify.py
"""

from oragon import Engine, LocalModel, Oragon, Settings, user

MODEL = LocalModel.QWEN2_5_1_5B

# Say what each label is for: a bare label invites guessing from single words.
TEAMS = {
    "BILLING": "payments, charges, refunds, invoices",
    "TECHNICAL": "crashes, errors, something in the app not working",
    "ACCOUNT": "login, password, email address, profile",
    "OTHER": "anything that is not a question about our product",
}

MESSAGES = [
    "I was charged twice for my subscription this month.",
    "The app crashes every time I open the settings page.",
    "How do I change the email address on my profile?",
    "My card was declined when I tried to upgrade.",
    "What's your favourite football team?",   # fits none of the teams
]


def main() -> None:
    with Oragon(engine=Engine.EMBEDDED, model=MODEL) as client:
        for message in MESSAGES:
            decision = client.chat.generate(
                messages=[user(f"Which team should handle this message?\n\n{message}")],
                response_format={"type": "choice", "choices": TEAMS},
            )
            # `matched` is False if the reply was none of your labels.
            team = decision.choice if decision.matched and decision.choice != "OTHER" else "a person"
            print(f"{team:12} {message}")

        # A yes/no decision you can branch on.
        decision = client.chat.generate(
            messages=[user("A customer writes: 'I was charged twice this month, please give me "
                           "my money back.' Is the customer asking for a refund?")],
            response_format={"type": "choice", "choices": ["YES", "NO"]},
            settings=Settings(temperature=0.0),
        )
        print("\nrefund request:", decision.choice)


if __name__ == "__main__":
    main()
