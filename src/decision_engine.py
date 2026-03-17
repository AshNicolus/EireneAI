"""Decision engine for combining model outputs and business logic."""


def decide_action(state, intensity, stress, energy, time):
    if stress >= 4 and intensity >= 4:
        return "box_breathing", "now"

    if energy <= 2:
        return "rest", "now"

    if state == "focused" and energy >= 3:
        return "deep_work", "within_15_min"

    if state == "restless":
        return "movement", "now"

    if state == "mixed":
        return "journaling", "later_today"

    if time == "night":
        return "sleep", "tonight"

    return "light_planning", "later_today"
