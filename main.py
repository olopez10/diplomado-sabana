import asyncio
from Configuracion import URL_A
from A2A.Cliente import consultar_agente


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
    asyncio.run(main())
