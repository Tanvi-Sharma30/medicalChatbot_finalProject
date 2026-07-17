# src/report_generator.py
# Generates a summary report from the chat conversation

import html


def generate_health_report(conversation_history):
    """
    Generates a summary of the user's chat session.
    Takes conversation_history = list of {'user': str, 'bot': str}
    """
    if not conversation_history:
        return "🩺 **Health Summary Report**\n\nNo conversation yet — ask a question first."

    report = "🩺 **Health Summary Report**\n\n"
    for turn in conversation_history:
        # Escape the user's raw text since it gets rendered as HTML on the
        # frontend — without this, a message like "<script>..." would run
        # in the browser of whoever views the report.
        safe_user_text = html.escape(turn["user"])
        report += f"👤 User: {safe_user_text}\n"
        report += f"🤖 MediBot: {turn['bot']}\n\n"
    report += "---\n✅ *Note: This report is AI-generated and for informational purposes only.*"
    return report
