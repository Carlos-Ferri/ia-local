"""Extração de metadados estruturados a partir dos nomes dos PDFs do ONS."""

import re

SUBMODULO_RE = re.compile(r"Subm[óo]dulo\s+(\d+\.\d+)", re.IGNORECASE)
MODULO_RE = re.compile(r"M[óo]dulo\s+(\d+)", re.IGNORECASE)
VERSAO_RE = re.compile(r"(Rev[_\s]*\d+(?:\.\d+)?|\d{4}\.\d{2})", re.IGNORECASE)


def parse_ons_filename(filename: str) -> dict[str, str]:
    """Extrai documento, módulo, submódulo e versão do nome de um PDF dos Procedimentos de Rede."""
    sub_matches = SUBMODULO_RE.findall(filename)
    submodulo = sub_matches[-1] if sub_matches else "desconhecido"

    mod_match = MODULO_RE.search(filename)
    if mod_match:
        modulo = mod_match.group(1)
    elif submodulo != "desconhecido":
        modulo = submodulo.split(".")[0]
    else:
        modulo = "desconhecido"

    ver_matches = VERSAO_RE.findall(filename)
    versao = ver_matches[-1].replace(" ", "_") if ver_matches else "sem_versao"

    return {
        "documento": filename,
        "modulo": modulo,
        "submodulo": submodulo,
        "versao": versao,
    }
