@echo off
title Network Intrusion Detection System
echo Starting Streamlit Web Application (Brave / Chrome Compatible)...
streamlit run app.py --server.enableXsrfProtection=false --server.enableCORS=false
pause
