
def get_stress_level(score):
    if score > 0.75:   return "High"
    elif score > 0.45: return "Medium"
    else:              return "Low"

def get_future_risk(score):
    if score > 0.75:   return "High Risk"
    elif score > 0.50: return "Moderate Risk"
    else:              return "Stable"
