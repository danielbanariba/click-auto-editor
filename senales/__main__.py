"""`python -m senales metal-tracker <recolectar|tendencias|paises|bandas>`: señales de metal-tracker.

Códigos de salida: 0 si salió bien, 1 si falló el sitio, la red o el archivo de datos (con el motivo en español),
2 si los argumentos están mal (lo avisa argparse).
"""
import argparse
import logging
import sys
from pathlib import Path

import config
from senales import bandas
from senales import metal_tracker as mt


def _entero_positivo(texto):
    try:
        valor = int(texto)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{texto!r} no es un número entero") from None
    if valor < 1:
        raise argparse.ArgumentTypeError("debe ser 1 o más")
    return valor


def _paginas(texto):
    valor = _entero_positivo(texto)
    if valor > mt.MAX_PAGINAS:
        raise argparse.ArgumentTypeError(
            f"máximo {mt.MAX_PAGINAS} páginas por corrida (12 lanzamientos cada una); es un tope de cortesía con el sitio")
    return valor


def _recortar(texto, ancho):
    texto = texto or "-"
    return texto if len(texto) <= ancho else texto[:ancho - 1] + "…"


def _imprimir_tabla(encabezados, filas, alineacion):
    """Tabla de texto con columnas del ancho justo. `alineacion`: "<" izquierda, ">" derecha, por columna."""
    anchos = [max(len(str(fila[i])) for fila in [encabezados, *filas]) for i in range(len(encabezados))]
    for fila in [encabezados, ["-" * ancho for ancho in anchos], *filas]:
        print("  ".join(f"{str(valor):{alineacion[i]}{anchos[i]}}" for i, valor in enumerate(fila)).rstrip())


def _recolectar(args, pedir, dormir, ahora):
    almacen = mt.Almacen(args.almacen)
    try:
        resumen = mt.recolectar(almacen, args.paginas, pedir=pedir, dormir=dormir, ahora=ahora, fuente=args.listado,
                                max_peticiones=args.max_peticiones)
    except mt.ErrorSitio:
        if almacen.ruta.exists():
            print(f"Lo recolectado antes del error quedó guardado en {almacen.ruta}.", file=sys.stderr)
        raise
    print(f"Listo: {resumen['nuevos']} nuevos, {resumen['actualizados']} actualizados, {resumen['omitidos']} omitidos; "
          f"{resumen['peticiones']} peticiones en {resumen['paginas']} página(s) de listado; "
          f"{resumen['total']} lanzamientos guardados en {almacen.ruta}.")
    if resumen["limite_alcanzado"]:
        print(f"Se llegó al tope de {args.max_peticiones} peticiones: quedó trabajo pendiente para la próxima corrida.")
    return 0


def _tendencias(args, ahora):
    almacen = mt.Almacen(args.almacen)
    if not almacen.lanzamientos:
        print("Todavía no hay datos: corre primero `python -m senales metal-tracker recolectar`.")
        return 0
    filas = mt.tendencias(almacen, args.dias, pais=args.pais, estilo=args.estilo, limite=args.limite, ahora=ahora)
    if not filas:
        print(f"Ningún lanzamiento con descargas medibles en los últimos {args.dias} días con esos filtros.")
        return 0
    print(f"Tendencias de los últimos {args.dias} días (descargas ganadas por día; "
          "'desde_agregado' = una sola foto: descargas totales entre días desde que se agregó)")
    _imprimir_tabla(
        ["#", "Banda - Álbum", "País", "Estilo", "Descargas", "Desc/día", "Método"],
        [[i, _recortar(f"{f['banda'] or '?'} - {f['album']}", 48), _recortar(f["pais"], 16), _recortar(f["estilo"], 24),
          f["descargas"], f"{f['por_dia']:.1f}", f["metodo"]] for i, f in enumerate(filas, 1)],
        "><<<>><",
    )
    return 0


def _paises(args, ahora):
    almacen = mt.Almacen(args.almacen)
    if not almacen.lanzamientos:
        print("Todavía no hay datos: corre primero `python -m senales metal-tracker recolectar`.")
        return 0
    filas = mt.por_pais(almacen, args.dias, ahora=ahora)
    if not filas:
        print(f"Ningún lanzamiento agregado en los últimos {args.dias} días.")
        return 0
    print(f"Países de los lanzamientos agregados en los últimos {args.dias} días")
    _imprimir_tabla(["País", "Lanzamientos", "Descargas"],
                    [[f["pais"], f["lanzamientos"], f["descargas"]] for f in filas], "<>>")
    return 0


def _bandas(args, pedir, dormir, ahora, listar_cola):
    try:
        resumen = bandas.consultar_bandas(pedir=pedir, dormir=dormir, ahora=ahora, listar_cola=listar_cola,
                                          ruta_popularidad=args.popularidad, ruta_almacen=args.almacen,
                                          max_peticiones=args.max_peticiones)
    except mt.ErrorSitio:
        if args.popularidad.exists():
            print(f"Lo consultado antes del error quedó guardado en {args.popularidad}.", file=sys.stderr)
        raise
    if not resumen["total_cola"]:
        print("La cola de DeathGrind está vacía (¿están montados los discos?): no hay bandas que consultar.")
        return 0
    print(f"Listo: {resumen['consultadas']} bandas consultadas en esta corrida "
          f"({resumen['encontradas']} con lanzamientos en metal-tracker); {resumen['peticiones']} peticiones.")
    if resumen["limite_alcanzado"]:
        print(f"Se llegó al tope de {args.max_peticiones} peticiones: la banda en curso se rehace en la próxima corrida.")
    print(f"Pendientes en la cola: {resumen['pendientes']} de {resumen['total_cola']} bandas. "
          f"Datos en {args.popularidad}.")
    if resumen["top"]:
        print(f"\nLas {len(resumen['top'])} bandas de la cola con más descargas")
        _imprimir_tabla(
            ["#", "Banda", "Descargas", "Lanzamientos", "Estilo"],
            [[i, _recortar(f["banda"], 36), f["descargas"], f["lanzamientos"], _recortar(f["estilo"], 24)]
             for i, f in enumerate(resumen["top"], 1)],
            "<<>><",
        )
    return 0


def _crear_parser():
    parser = argparse.ArgumentParser(prog="python -m senales", description="Señales de tendencia para elegir temas.")
    fuentes = parser.add_subparsers(dest="fuente", required=True, metavar="fuente")
    metal = fuentes.add_parser("metal-tracker", help="metadatos de en.metal-tracker.com (nunca torrents ni audio)")
    ordenes = metal.add_subparsers(dest="orden", required=True, metavar="orden")
    comun = argparse.ArgumentParser(add_help=False)
    comun.add_argument("--almacen", type=Path, default=mt.RUTA_ALMACEN, help="archivo JSON de datos (por defecto %(default)s)")

    rec = ordenes.add_parser("recolectar", parents=[comun], help="lee lanzamientos nuevos y refresca los de menos de 14 días")
    rec.add_argument("--paginas", type=_paginas, default=3, help=f"páginas de listado, 1 a {mt.MAX_PAGINAS} (por defecto 3)")
    rec.add_argument("--listado", choices=mt.FUENTES, default="nuevos",
                     help="'nuevos' (todos los torrents, más nuevos primero) o 'charts' (una sola página)")
    rec.add_argument("--max-peticiones", type=_entero_positivo, default=mt.MAX_PETICIONES,
                     help="tope de peticiones por corrida (por defecto %(default)s)")

    ban = ordenes.add_parser(
        "bandas", parents=[comun], help="descargas en metal-tracker de cada banda de la cola de DeathGrind")
    ban.add_argument("--popularidad", type=Path, default=config.RUTA_POPULARIDAD_BANDAS,
                     help="archivo de popularidad que se escribe (por defecto %(default)s)")
    ban.add_argument("--max-peticiones", type=_entero_positivo, default=mt.MAX_PETICIONES,
                     help="tope de peticiones por corrida (por defecto %(default)s)")

    ten = ordenes.add_parser("tendencias", parents=[comun], help="lanzamientos que más descargas ganan por día")
    ten.add_argument("--dias", type=_entero_positivo, default=7)
    ten.add_argument("--pais", help="nombre del país, en inglés o español")
    ten.add_argument("--estilo", help="texto del estilo, por ejemplo 'death metal'")
    ten.add_argument("--limite", type=_entero_positivo, default=20)

    pai = ordenes.add_parser("paises", parents=[comun], help="lanzamientos y descargas por país")
    pai.add_argument("--dias", type=_entero_positivo, default=30)
    return parser


def main(argv=None, pedir=None, dormir=None, ahora=None, listar_cola=None):
    """Punto de entrada. `pedir`, `dormir`, `ahora` y `listar_cola` se inyectan en las pruebas; en uso real quedan en None."""
    args = _crear_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        if args.orden == "recolectar":
            return _recolectar(args, pedir, dormir, ahora)
        if args.orden == "bandas":
            return _bandas(args, pedir, dormir, ahora, listar_cola)
        if args.orden == "tendencias":
            return _tendencias(args, ahora)
        return _paises(args, ahora)
    except (mt.ErrorSitio, mt.ErrorAlmacen) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
