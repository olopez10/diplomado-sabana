"""Lee config.json; las credenciales permanecen en secrets/.env."""
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter

BASE = Path(__file__).resolve().parent.parent
with (Path(__file__).resolve().parent / 'config.json').open(encoding='utf-8') as archivo:
    CONFIG = json.load(archivo)

# El archivo del proyecto prevalece sobre variables vacías exportadas en la terminal.
load_dotenv(BASE / 'secrets' / '.env', override=True)
URL_A = CONFIG['agentes']['agente_a']['url']
URL_B = CONFIG['agentes']['agente_b']['url']


def modelo():
    api_key = os.getenv('OPENROUTER_API_KEY', '').strip()
    if not api_key:
        raise ValueError('Falta OPENROUTER_API_KEY en secrets/.env.')
    if not CONFIG['llm'].get('model'):
        raise ValueError('Falta llm.model en Configuracion_Teach/config.json.')
    return ChatOpenRouter(
        api_key=api_key,
        model=CONFIG['llm']['model']
    )
