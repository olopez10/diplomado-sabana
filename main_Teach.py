import asyncio
from Configuracion_Teach import URL_A
from A2A_Teach.Cliente import consultar_agente


async def main():
    while True:
        usuario = input('\nUsuario: ').strip()
        if usuario.lower() == 'salir':
            break
        if usuario:
            try:
                print('Agente:', await consultar_agente(URL_A, usuario))
            except Exception as error:
                print('Error:', error)

if __name__ == '__main__':
    try:
        asyncio.run(main())
    except (KeyboardInterrupt, EOFError):
        print('\nHasta luego.')
