"""Shared validation of the Python initial-data solver settings."""


def get_twopuncture_settings(input_data):
    """Return settings for the generated parfile and the matching build target.

    Older input modules without these optional attributes retain the CPU mini
    defaults. The C++ executable also accepts command-line overrides directly.
    """
    result = {}
    specifications = (
        ("preconditioner", "TwoPuncture_Preconditioner", "mini", ("mini", "relax")),
        ("backend", "TwoPuncture_Backend", "cpu", ("cpu", "cuda")),
        ("spectral_backend", "TwoPuncture_Spectral_Backend", "cpu", ("cpu", "cuda")),
    )
    for key, attribute, default, choices in specifications:
        value = getattr(input_data, attribute, default)
        if value not in choices:
            raise ValueError(
                "{} must be one of {}, got {!r}".format(
                    attribute, ", ".join(choices), value
                )
            )
        result[key] = value
    return result
