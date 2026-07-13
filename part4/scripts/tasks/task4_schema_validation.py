import jsonschema

def get_schema():
    schema = {
        "type": "object",
        "properties": {
            "prediction_label": {"type": "string"},
            "confidence_level": {"type": "string", "enum": ["low", "medium", "high"]},
            "top_reason": {"type": "string"},
            "second_reason": {"type": "string"},
            "next_step": {"type": "string"}
        },
        "required": ["prediction_label", "confidence_level", "top_reason", "second_reason", "next_step"]
    }
    return schema

def validate_json(parsed_dict):
    schema = get_schema()
    try:
        jsonschema.validate(instance=parsed_dict, schema=schema)
        return True, "pass"
    except jsonschema.ValidationError as e:
        return False, str(e)
