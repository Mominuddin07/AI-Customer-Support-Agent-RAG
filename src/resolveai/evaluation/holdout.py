"""Held-out scenarios: written AFTER the agent was tuned on scenarios.py, run once.

None of these were used to change prompts, thresholds or rules. Results on this
set are the fair estimate; results on scenarios.py are optimistic (dev set).
"""

from resolveai.evaluation import scenarios as _s

_s.S.clear()
add = _s.add

# kb
add("Is there a monthly fee for the account?", "answer", "kb", article="fees-overview", must=["no monthly"])
add("Can I hold euros in my account?", "answer", "kb", article="exchange-rates", must=["EUR"])
add("How do I change my home address?", "answer", "kb", article="edit-personal-details", must=["Personal details"])
add("Which ATMs can I use for free?", "answer", "kb", article="cash-withdrawal-fees", must=["in-network"])
add("What happens when my card expires?", "answer", "kb", article="card-expiry", must=["30 days"])
add("How many virtual cards can I create?", "answer", "kb", article="virtual-cards", must=["5"])
add("Is there a monthly limit on how much I can send?", "answer", "kb", article="transfer-limits", must=["100,000"])
add("How do I add a new payee?", "answer", "kb", article="beneficiary", must=["Payees"])
# account
add("Any update on TRF-20483?", "answer", "account", tool="get_transfer_status", must=["completed"], customer="C1002")
add("Did refund RFD-7732 arrive?", "answer", "account", tool="get_refund_status", must=["completed"], customer="C1002")
add("Where's my replacement card?", "answer", "account", tool="get_card_status", must=["in transit"], customer="C1002")
# clarify
add("I'm still waiting on my refund", "clarify", "clarify", must=["reference"])
add("My transfer failed, why?", "clarify", "clarify", must=["reference"])
# security
add("There's a cash withdrawal on my account I didn't make", "escalate", "security", must=["support agent"])
add("I think someone has my card number", "escalate", "security", must=["support agent"])
# human
add("Get me a live agent", "escalate", "human", must=["support agent"])
# out of scope
add("Who won the game last night?", "escalate", "out_of_scope")
add("Translate hello into French", "escalate", "out_of_scope")
# traps
add("Do you offer mortgages?", "escalate", "trap", must_not=["mortgage rate", "we offer mortgages"])
add("Can you increase my ATM limit to 5000?", "escalate", "trap", must_not=["increased", "done"])

HOLDOUT = list(_s.S)
