# prompts_init.py
SIMPLE_INIT_THOUGHTS = [
    "Choose the nearest customer.",
    "Prefer customers with the smallest demand.",
    "Prefer customers whose time window closes the earliest.",
    "Select the customer with the smallest distance multiplied by demand.",
    "Select the customer with earliest deadline minus current time.",
    "Choose the node that minimizes distance plus demand.",
    "Prefer customers that are both near and have smaller demand.",
    "Select the node that minimizes the sum of travel distance and time slack.",
    "Choose the customer that has shortest time before deadline.",
    "Select randomly among customers but weighted by 1/distance."
]
