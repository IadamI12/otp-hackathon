# OTP Bank IT Hackathon 2026

A Hackathon döntőjére készült beadása a Könnyed Majonéz csapatnak.

## Projekt indítása
Először létre kell hozni a gyökérmappában egy .env fájlt a kulcsokkal a modellekhez és as litellm hez. (Discord)

Gyökérmappában az alábbi parancs kiadásával:

    docker compose up --build

Ez először buildeli a pythont futtató konténereket a mellettük található dockerfile alapján, illetve letölti az eleve használatra kész imageket (ghcr.io/berriai/litellm). Utána pedig elindítja mindegyiket. A --build flag azért kell, ha módosítod valamelyik python fájlt akkor mindenképp újra buildeljen.
Végül a szolgáltatás felhasználói felülete a localhost 8501 - es portján érhető el.

## Litellm teszt
A litellm helyes működését ezzel a paranccsal lehet tesztelni:

    curl http://localhost:4000/v1/chat/completions \
        -H "Authorization: Bearer $litellm-master-key" \
        -H "Content-Type: application/json" \
        -d '{
      "model": "coding-low",
      "messages": [{"role": "user", "content": "Reply with exactly: OK"}]
    }'

Már van a frontend oldalon egy gomb ami ugyanezt a tesztet hajtja végre.

<img width="300" height="300" alt="image" src="https://github.com/user-attachments/assets/1977c06a-d651-4d15-a253-281e9903d1d3" />

