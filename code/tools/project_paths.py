"""Resolve archived local path provenance without modifying frozen records."""
from functools import lru_cache
from pathlib import Path
import hashlib
import json

CODE = Path(__file__).resolve().parents[1]
BASE = CODE.parent


@lru_cache(maxsize=1)
def name_map():
    path = BASE/'logs/research_layout_20261209/name_map.json'
    return json.loads(path.read_text()) if path.exists() else {}


def recorded_path(value):
    text = str(value)
    old_code = '\u4ee3\u7801'
    prefixes = [
        (str(BASE/'H-JEPA-main.'), CODE),
        (str(BASE/'H-JEPA-main'), CODE),
        ('/home/user/桌面/H-JEPA-main./H-JEPA-main', CODE),
        (str(BASE/old_code), CODE),
    ]
    for old, new in prefixes:
        if text == old or text.startswith(old + '/'):
            text = str(new) + text[len(old):]
            break
    path = Path(text)
    if not path.is_absolute():
        path = (BASE if path.parts[0] in ('results','models','data','logs','archives') else CODE)/path
    try:
        relative = path.relative_to(BASE)
    except ValueError:
        return path
    result = BASE
    names = name_map()
    for part in relative.parts:
        replacement = names.get(part, part)
        if replacement == part and any(ord(c)>127 for c in part):
            suffix = ''.join(Path(part).suffixes)
            key = hashlib.sha256(part.encode()).hexdigest()[:12]
            replacement = next((v for v in ['record_'+key+suffix,'collection_'+key+suffix]
                                if (result/v).exists() or (result/v).is_symlink()), part)
        result = result/replacement
    # Historic paths are data; current execution never needs directory aliases.
    for old, new in [
        (CODE/'scripts/data/bruce', CODE/'control'),
        (CODE/'simulation/data/bruce', CODE/'control'),
        (CODE/'scripts', CODE/'simulation'),
        (CODE/'output', BASE/'results/experiments'),
    ]:
        if result == old or result.is_relative_to(old):
            result = new/result.relative_to(old)
            break
    alias_file = BASE/'logs/research_layout_20261209/path_aliases.json'
    aliases = json.loads(alias_file.read_text()) if alias_file.exists() else {}
    for old, new in aliases.items():
        if str(result) == old or str(result).startswith(old + '/'):
            return Path(new + str(result)[len(old):])
    return result


def relocate(value):
    if isinstance(value, dict):
        return {key: relocate(item) for key,item in value.items()}
    if isinstance(value, list):
        return [relocate(item) for item in value]
    if isinstance(value, str) and (value.startswith(str(BASE)+'/') or
                                  value.startswith('/home/user/桌面/H-JEPA-main./H-JEPA-main/') or
                                  value.startswith('output/') or
                                  value.startswith('scripts/')):
        return str(recorded_path(value))
    return value
