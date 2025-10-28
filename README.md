# Rotary Drum Filter Model (Polymath → Python) - v3

This version includes:
- Water level drops to starting level at each backwash event
- Visual red dashed lines marking backwash times on plot
- Qi input in m³/h (converted internally to m³/s)
- No upper limits on Cs, Drum Length and Drum Diameter
- Drum diameter input instead of radius
- Backwash interval and duration inputs (seconds)
- Head loss estimate shown on sidebar (Eq.3.12, a0=0.28, a1=0.65)
- Simulation time default: 240 s (4 minutes)
