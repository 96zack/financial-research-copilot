PERCENTAGE_CHANGE_TOOL = {
    "type": "function",
    "name": "calculate_percentage_change",
    "description": (
        "Calculate the percentage change from an old value "
        "to a new value. Returns a percentage, not a decimal "
        "ratio. The old value must be nonzero."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "old_value": {
                "type": "number",
                "description": "The original value before the change.",
            },
            "new_value": {
                "type": "number",
                "description": "The updated value after the change.",
            },
        },
        "required": ["old_value", "new_value"],
        "additionalProperties": False,
    },
    "strict": True,
}
