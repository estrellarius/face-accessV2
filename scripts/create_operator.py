"""
Создание учётной записи оператора для входа в систему.

Использование:
    python scripts/create_operator.py admin
    (запросит пароль интерактивно)
"""
import os
import sys
import getpass

# чтобы найти модули проекта из родительской папки
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import bcrypt
from database import add_operator, get_operator_by_username


def main():
    if len(sys.argv) < 2:
        print("Использование: python scripts/create_operator.py <username>")
        sys.exit(1)

    username = sys.argv[1].strip()

    if get_operator_by_username(username):
        print(f"Оператор '{username}' уже существует")
        sys.exit(1)

    password = getpass.getpass("Пароль: ")
    confirm  = getpass.getpass("Повтор:  ")
    if password != confirm:
        print("Пароли не совпадают")
        sys.exit(1)
    if len(password) < 6:
        print("Пароль слишком короткий (минимум 6 символов)")
        sys.exit(1)

    pw_hash = bcrypt.hashpw(password.encode("utf-8"),
                             bcrypt.gensalt(rounds=12)).decode("utf-8")
    op_id = add_operator(username, pw_hash)
    print(f"Создан оператор '{username}' (id={op_id})")


if __name__ == "__main__":
    main()