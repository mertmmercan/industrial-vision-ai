"""API key management for machines (run on the server; there is no HTTP endpoint for this).

    python -m src.security.keys create --name hat1-kamera --scope inspect
    python -m src.security.keys create --name panel --scope inspect --scope read
    python -m src.security.keys list
    python -m src.security.keys rotate hat1-kamera --grace-hours 24
    python -m src.security.keys revoke hat1-kamera          (or a 12-char key id)

The plaintext key is printed once, to stdout only. It is never logged or stored.
"""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime, timedelta

from src.storage.api_keys import SCOPES, APIKeyStore, KeyInfo, KeyStoreError


def _open_store() -> APIKeyStore:
    from src.utils.config import Secrets, load_config, resolve_database_url

    secrets_ = Secrets()
    config = load_config(secrets_.config_path, secrets_.environment)
    return APIKeyStore(resolve_database_url(config, secrets_))


def _fmt(dt: datetime | None) -> str:
    return dt.astimezone(UTC).strftime("%Y-%m-%d %H:%M") if dt else "-"


def _expiry(args: argparse.Namespace) -> timedelta | None:
    if args.no_expiry:
        return None
    if not 1 <= args.expires_days <= 3650:
        raise KeyStoreError("--expires-days must be between 1 and 3650")
    return timedelta(days=args.expires_days)


def _print_new_key(key: str, info: KeyInfo, quiet: bool) -> None:
    if quiet:
        print(key)
        return
    print(f"Anahtar oluşturuldu: {info.name}  (id: {info.key_id}, yetkiler: {', '.join(info.scopes)}, "
          f"son kullanma: {_fmt(info.expires_at) if info.expires_at else 'yok'})")
    print("Anahtar YALNIZCA ŞİMDİ gösteriliyor; makinenin yapılandırmasına güvenli şekilde girin:\n")
    print(f"    {key}\n")


def _cmd_list(store: APIKeyStore) -> None:
    rows = store.list()
    if not rows:
        print("Kayıtlı anahtar yok.")
        return
    now = datetime.now(UTC)
    print(f"{'id':<13}{'ad':<24}{'yetkiler':<15}{'durum':<9}{'son kullanma':<18}{'son kullanım':<17}")
    for r in rows:
        status = r.status(now)
        if status == "active" and r.expires_at and r.expires_at - now < timedelta(days=30):
            status = "BİTİYOR"
        print(f"{r.key_id:<13}{r.name:<24}{','.join(r.scopes):<15}{status:<9}"
              f"{_fmt(r.expires_at):<18}{_fmt(r.last_used_at):<17}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m src.security.keys", description="Makine API anahtarı yönetimi")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("create", help="yeni anahtar oluştur")
    c.add_argument("--name", required=True, help="makine/istasyon adı, ör. hat1-kamera")
    c.add_argument("--scope", action="append", required=True, choices=SCOPES,
                   help="inspect: görüntü gönderir, read: sonuçları okur (birden fazla verilebilir)")
    c.add_argument("--expires-days", type=int, default=365)
    c.add_argument("--no-expiry", action="store_true", help="süresiz (önerilmez)")
    c.add_argument("--quiet", action="store_true", help="yalnızca anahtarı yazdır (betikler için)")

    sub.add_parser("list", help="anahtarları listele (gizli kısımlar asla gösterilmez)")

    r = sub.add_parser("revoke", help="anahtarı hemen iptal et")
    r.add_argument("name_or_id")

    ro = sub.add_parser("rotate", help="yeni anahtar üret, eskisini geçiş süresi sonunda kapat")
    ro.add_argument("name")
    ro.add_argument("--grace-hours", type=float, default=0.0,
                    help="eski anahtarın çalışmaya devam edeceği süre (0 = hemen kapat)")
    ro.add_argument("--expires-days", type=int, default=365)
    ro.add_argument("--no-expiry", action="store_true")
    ro.add_argument("--quiet", action="store_true")
    return p


def main(argv: list[str] | None = None, store: APIKeyStore | None = None) -> int:
    args = build_parser().parse_args(argv)
    store = store or _open_store()
    try:
        if args.cmd == "create":
            key, info = store.create(args.name, args.scope, _expiry(args))
            _print_new_key(key, info, args.quiet)
        elif args.cmd == "list":
            _cmd_list(store)
        elif args.cmd == "revoke":
            n = store.revoke(args.name_or_id)
            print(f"{n} anahtar iptal edildi." if n else "Etkin anahtar bulunamadı.")
            return 0 if n else 1
        elif args.cmd == "rotate":
            if not 0 <= args.grace_hours <= 24 * 30:
                raise KeyStoreError("--grace-hours must be between 0 and 720")
            key, info, retired = store.rotate(args.name, _expiry(args), timedelta(hours=args.grace_hours))
            _print_new_key(key, info, args.quiet)
            if not args.quiet:
                when = "hemen" if args.grace_hours == 0 else f"{args.grace_hours:g} saat sonra"
                print(f"Eski {retired} anahtar {when} devre dışı kalacak.")
    except KeyStoreError as exc:
        print(f"Hata: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
