#!/bin/bash
# DOPPEL API usage examples

BASE="http://localhost:8000"

echo "=== 1. Health Check ==="
curl -s "$BASE/health" | python -m json.tool

echo -e "\n=== 2. Face Quality Check ==="
curl -s -X POST -F "image=@photo.jpg" "$BASE/v1/embed" | python -m json.tool

echo -e "\n=== 3. Enroll Person ==="
curl -s -X POST \
  -F "image=@person_a_1.jpg" \
  -F "external_id=user_001" \
  -F "display_name=Alice" \
  "$BASE/v1/enroll" | python -m json.tool

echo -e "\n=== 4. Enroll Second Face (Same Person) ==="
curl -s -X POST \
  -F "image=@person_a_2.jpg" \
  -F "external_id=user_001" \
  "$BASE/v1/enroll" | python -m json.tool

echo -e "\n=== 5. List Identities ==="
curl -s "$BASE/v1/identities" | python -m json.tool

echo -e "\n=== 6. 1:1 Verify — Same Person ==="
curl -s -X POST \
  -F "image_a=@person_a_1.jpg" \
  -F "image_b=@person_a_2.jpg" \
  "$BASE/v1/verify" | python -m json.tool

echo -e "\n=== 7. 1:1 Verify — Different People ==="
curl -s -X POST \
  -F "image_a=@person_a_1.jpg" \
  -F "image_b=@person_b_1.jpg" \
  "$BASE/v1/verify" | python -m json.tool

echo -e "\n=== 8. 1:N Identify ==="
curl -s -X POST \
  -F "image=@person_a_1.jpg" \
  "$BASE/v1/identify" | python -m json.tool

echo -e "\n=== 9. Delete Identity ==="
curl -s -X DELETE "$BASE/v1/identities/user_001" | python -m json.tool
