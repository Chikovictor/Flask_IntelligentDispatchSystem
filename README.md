# Intelligent Public Transport Dispatch (Flask, Mombasa 8x8)

This project provides a runnable Flask web app with:

- Manager Dashboard: metrics, live map, dispatch feed, hotspot controls, A* test
- Driver Interface: mock login, assignment view, idle/busy toggle
- Passenger Interface: pickup-only ride request, ETA, assigned vehicle tracking

AI components:

- Search (A*): shortest path distances on 8x8 Mombasa grid network
- Reasoning (Rule-Based): idle filtering + score rules + tie-break by vehicle ID
- ML Classification: Logistic Regression demand prediction for high-demand zones

## Run

```powershell
python -m pip install -r requirements.txt
python app.py
```

Open:

- Manager: `http://127.0.0.1:5000/manager`
- Driver: `http://127.0.0.1:5000/driver`
- Passenger: `http://127.0.0.1:5000/passenger`
