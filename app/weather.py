import requests

API_KEY = "aa724e5df57ddfc365fd7484f9abf81a"
from app.district_city_map import district_city_map

def get_weather_data(district):

    try:

        city = district_city_map.get(district.upper(), district)

        url = f"http://api.openweathermap.org/data/2.5/forecast?q={city},IN&appid={API_KEY}&units=metric"

        response = requests.get(url, timeout=5)
        data = response.json()

        if "list" not in data:
            print("Forecast API error:", data)
            return 25.0, 2000.0
        
        temps = []
        rain_total = 0.0

        for item in data["list"][:40]:
            
            temp = item.get("main", {}).get("temp")
            if temp is not None:
                temps.append(temp)

            rain_total += item.get("rain", {}).get("3h", 0.0)

        if len(temps) == 0:
            return 25.0, 2000.0

        avg_temp = sum(temps)/len(temps)

        

        return float(avg_temp), float(rain_total)
    
    except Exception as e:
        print("Forecast API failed:", e)
        return 25.0, 2000.0