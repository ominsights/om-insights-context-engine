#!/bin/bash
cd /Users/yaswanthmuppala/Om_Projects
echo "Starting absolute cluster boot via start_all.sh..."
bash start_all.sh > /dev/null 2>&1 &

echo "Waiting for Context Engine to bind to port 8000 (polling up to 30s)..."
max_attempts=30
attempt=0
while ! curl -s http://localhost:8000/docs > /dev/null; do
  sleep 1
  attempt=$((attempt+1))
  if [ $attempt -ge $max_attempts ]; then
      echo "ERROR: Server failed to bind to port 8000!"
      exit 1
  fi
done
echo "Server is successfully up and running!"

cd /Users/yaswanthmuppala/Om_Projects/om-insights-context-engine
echo "Executing physical network persistence payload against the live API..."
.venv/bin/python /Users/yaswanthmuppala/.gemini/antigravity/brain/0ee8c658-a574-4812-9c37-4031edf402fb/scratch/network_test.py
