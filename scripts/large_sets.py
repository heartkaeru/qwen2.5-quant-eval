"""Масштабируемые генераторы для крупных категорий набора.

Используется из scripts/build_prompts.py: дополняет ручной набор до нужного
размера. Эталон во всех заданиях считает программа, поэтому разметка не нужна.
"""

import json
import random
from datetime import date, datetime, timedelta
from math import gcd

# ---------------------------------------------------------------- генераторы

WORDS = """арбуз банан вишня груша дуб ель жёлудь зонт ива камень лимон море носок облако
перо роза сосна трава улитка фонарь хлеб цветок чайник шкаф щука экран юбка яблоко якорь
берег ветер глобус дерево забор книга лодка мост нитка огонь папка ракета стол тетрадь
утюг ферма холм цапля чашка шарф эхо гитара дорога ежевика жираф закат изба картина
лампа магнит ножницы орех поляна радуга сумка тарелка улица флаг хомяк царь часы шапка
щётка электрон юла ягода аптека барабан волна гвоздь диван енот замок игла кабан лиса
метро ноты озеро печь рыба совок тропа утка фиалка халат цирк чемодан шахта щенок
экзамен юноша яхта бумага вагон город дрова енотик зарядка кисть линейка мельница норка
отвёртка платье ручка скамья телефон улей фасоль художник цифра чеснок шутка
автобус альбом ананас асфальт батон башня бинокль блокнот бобр бочка браслет брюки булка
буква бутылка ванна ваза ветка вилка водопад воздух воробей ворота вышка газета галстук
гвоздика гнездо горшок грабли гриб гусь дверь дельфин деревня дневник доктор дом дупло
дыня журнал жилет жук зайка залив запах здание зебра зеркало зима змея зубр какао калитка
канал картофель кастрюля кефир кирпич клетка ключ кнопка ковёр колодец комар компот корзина
корова костёр кофта кран кресло кролик кровать крючок кубик кукла куст лейка лестница лето
лист лопата лось лук луна лыжи магазин малина масло машина мёд медаль мел метла молоко
морковь музей муха мыло мышка небо овощ одеяло окно олень осень осёл остров очки пакет
пальто пенал песок петух пирог письмо плита погода поезд полка помидор потолок почта
праздник принтер пружина пряник птица пуговица пылесос пятно радиатор ранец растение ремень
репа речка робот ромашка рубашка ручей салют сапоги сахар свеча свитер седло серебро сироп
скала сковорода слива слон снег сова соль сосед спорт стакан станция стена степь стекло
стул суп сцена сыр тайна творог театр тень торт точка трактор труба туман тыква тюлень
удочка ужин узор улыбка утро ухо учебник факел фартук фен фляга фрукт футболка хобот холст
хор цепочка чай черепаха чердак черника чехол чулан шарик швабра шёлк шишка шкатулка шлем
шляпа шнур шоколад шорты шоссе шпинат шторм шуба щавель щепка щит эклер эскимо этаж юг
ярмарка ящик""".split()
WORDS = [w for w in dict.fromkeys(WORDS)]
WORDS_NO_YO = [w for w in WORDS if "ё" not in w]
NAMES = ["Анна", "Борис", "Вера", "Глеб", "Дина", "Егор", "Жанна", "Игорь", "Кира",
         "Лев", "Мила", "Назар", "Ольга", "Павел", "Рита", "Семён", "Тимур", "Ульяна",
         "Фёдор", "Хлоя", "Эмма", "Юра", "Яна", "Алиса", "Марк", "Нина", "Олег", "Петя"]
CITIES = ["Казань", "Пермь", "Омск", "Уфа", "Томск", "Сочи", "Курск", "Тула", "Псков",
          "Орёл", "Самара", "Рязань", "Тверь", "Липецк", "Киров", "Ярославль"]
THINGS = [("яблок", "яблоко"), ("конфет", "конфета"), ("книг", "книга"), ("карандашей", "карандаш"),
          ("марок", "марка"), ("открыток", "открытка"), ("наклеек", "наклейка"),
          ("шариков", "шарик"), ("монет", "монета"), ("ракушек", "ракушка")]
DAYS = ["понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье"]
MONTHS_GEN = ["января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа",
              "сентября", "октября", "ноября", "декабря"]
VOWELS = set("аеёиоуыэюя")
ROMAN = [(1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"),
         (90, "XC"), (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"),
         (4, "IV"), (1, "I")]


def to_roman(number):
    result = []
    for value, symbol in ROMAN:
        while number >= value:
            result.append(symbol)
            number -= value
    return "".join(result)


def is_prime(number):
    return number > 1 and all(number % d for d in range(2, int(number ** 0.5) + 1))


def filler(add, seen, rng, category, prefix, check):
    """fill(count, factory): добавляет уникальные задания, пока не наберёт count."""
    def fill(count, factory):
        made = attempts = 0
        while made < count:
            attempts += 1
            if attempts > count * 2000 + 2000:
                raise RuntimeError(f"{prefix}/{factory.__name__}: не набрать {count} уникальных заданий")
            item = factory()
            if item is None:
                continue
            prompt, expected, difficulty = item
            if prompt in seen:
                continue
            seen.add(prompt)
            add(category, prefix, prompt, check=check, expected=expected,
                difficulty=difficulty, source="gen")
            made += 1
    return fill


def plural(n, one, few, many):
    if n % 10 == 1 and n % 100 != 11:
        return one
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return few
    return many


def build_math_extra(add, rng, seen, count):
    fill = filler(add, seen, rng, "math", "mathx", "exact")
    ONLY = "Ответь только "

    def families():
        r = rng

        def mul():
            a, b = r.randint(100, 999), r.randint(11, 99)
            return f"Вычисли {a} * {b}. {ONLY}целым числом.", str(a * b), "medium"

        def addsub():
            a, b, c = r.randint(1000, 9999), r.randint(100, 999), r.randint(100, 5000)
            return f"Вычисли {a} - {b} + {c}. {ONLY}целым числом.", str(a - b + c), "easy"

        def brackets():
            a, b, c, d = r.randint(2, 20), r.randint(2, 20), r.randint(2, 20), r.randint(2, 9)
            return (f"Вычисли ({a} + {b}) * {c} - {d}. {ONLY}целым числом.",
                    str((a + b) * c - d), "medium")

        def remainder():
            a, b = r.randint(50, 999), r.randint(3, 19)
            return f"Найди остаток от деления {a} на {b}. {ONLY}числом.", str(a % b), "medium"

        def quotient():
            b, q = r.randint(3, 19), r.randint(10, 99)
            a = b * q + r.randint(0, b - 1)
            return f"Чему равно целое частное при делении {a} на {b}? {ONLY}числом.", str(q), "medium"

        def gcd_task():
            g = r.randint(2, 12)
            a, b = g * r.randint(2, 15), g * r.randint(2, 15)
            return f"Найди наибольший общий делитель чисел {a} и {b}. {ONLY}числом.", str(gcd(a, b)), "medium"

        def lcm_task():
            a, b = r.randint(2, 15), r.randint(2, 15)
            return f"Найди наименьшее общее кратное чисел {a} и {b}. {ONLY}числом.", str(a * b // gcd(a, b)), "medium"

        def fractions():
            b, d = r.randint(2, 9), r.randint(2, 9)
            a, c = r.randint(1, b - 1), r.randint(1, d - 1)
            num, den = a * d + c * b, b * d
            g = gcd(num, den)
            num, den = num // g, den // g
            if den == 1:
                return None
            return (f"Вычисли {a}/{b} + {c}/{d}. Ответь несократимой дробью в виде p/q.",
                    f"{num}/{den}", "hard")

        def average():
            nums = [r.randint(5, 95) for _ in range(5)]
            nums[-1] += (-sum(nums)) % 5
            return (f"Найди среднее арифметическое чисел {', '.join(map(str, nums))}. {ONLY}числом.",
                    str(sum(nums) // 5), "medium")

        def bin_to_dec():
            n = r.randint(9, 255)
            return (f"Переведи двоичное число {bin(n)[2:]} в десятичную систему. {ONLY}числом.",
                    str(n), "hard")

        def dec_to_bin():
            n = r.randint(9, 255)
            return f"Запиши число {n} в двоичной системе счисления. {ONLY}нулями и единицами.", bin(n)[2:], "hard"

        def roman_to_num():
            n = r.randint(4, 3999)
            return f"Какое число записано римскими цифрами {to_roman(n)}? {ONLY}арабским числом.", str(n), "hard"

        def num_to_roman():
            n = r.randint(4, 3999)
            return f"Запиши число {n} римскими цифрами. {ONLY}римским числом.", to_roman(n), "hard"

        def prime_check():
            n = r.randint(20, 400)
            return f"Является ли число {n} простым? {ONLY}«да» или «нет».", "да" if is_prime(n) else "нет", "medium"

        def digit_sum():
            n = r.randint(1000, 999999)
            return f"Найди сумму цифр числа {n}. {ONLY}числом.", str(sum(map(int, str(n)))), "easy"

        def sequence():
            first, step, k = r.randint(-5, 30), r.randint(2, 9), r.randint(8, 20)
            terms = ", ".join(str(first + step * i) for i in range(4))
            return (f"Арифметическая прогрессия: {terms}, ... Чему равен её {k}-й член? {ONLY}числом.",
                    str(first + step * (k - 1)), "medium")

        def rectangle():
            a, b = r.randint(3, 40), r.randint(3, 40)
            if r.random() < 0.5:
                return f"Площадь прямоугольника со сторонами {a} см и {b} см? {ONLY}числом в см².", str(a * b), "easy"
            return f"Периметр прямоугольника со сторонами {a} см и {b} см? {ONLY}числом в см.", str(2 * (a + b)), "easy"

        def distance():
            speed, hours = r.randint(30, 110), r.randint(2, 9)
            kind = r.choice(["distance", "time", "speed"])
            if kind == "distance":
                return (f"Автомобиль едет со скоростью {speed} км/ч {hours} ч. Сколько километров он проедет? {ONLY}числом.",
                        str(speed * hours), "easy")
            if kind == "time":
                return (f"Поезд проехал {speed * hours} км со скоростью {speed} км/ч. Сколько часов он был в пути? {ONLY}числом.",
                        str(hours), "medium")
            return (f"Велосипедист проехал {speed * hours} км за {hours} ч. С какой скоростью (км/ч) он ехал? {ONLY}числом.",
                    str(speed), "medium")

        def interest():
            principal, rate, years = r.randrange(1000, 20000, 500), r.choice([2, 4, 5, 8, 10]), r.randint(2, 5)
            return (f"Вклад {principal} рублей, простой процент {rate}% годовых. Сколько рублей процентов за {years} "
                    f"{plural(years, 'год', 'года', 'лет')}? {ONLY}числом.", str(principal * rate * years // 100), "hard")

        def percent_change():
            base = r.randrange(40, 600, 10)
            pct = r.choice([10, 20, 25, 50])
            if (base * pct) % 100:
                return None
            up = r.random() < 0.5
            value = base + base * pct // 100 if up else base - base * pct // 100
            word = "увеличили" if up else "уменьшили"
            return f"Число {base} {word} на {pct}%. Какое число получилось? {ONLY}числом.", str(value), "medium"

        def time_add():
            h, m = r.randint(0, 23), r.randrange(0, 60, 5)
            dh, dm = r.randint(0, 5), r.randrange(5, 60, 5)
            end = datetime(2024, 1, 1, h, m) + timedelta(hours=dh, minutes=dm)
            return (f"Поезд отправился в {h:02d}:{m:02d} и ехал {dh} ч {dm} мин. Во сколько он прибыл? "
                    "Ответь в формате ЧЧ:ММ.", end.strftime("%H:%M"), "hard")

        def units():
            kind = r.choice(["h", "km", "kg", "min"])
            a = r.randint(2, 45)
            if kind == "h":
                return f"Сколько минут в {a} часах? {ONLY}числом.", str(a * 60), "easy"
            if kind == "km":
                return f"Сколько метров в {a} км? {ONLY}числом.", str(a * 1000), "easy"
            if kind == "kg":
                return f"Сколько граммов в {a} кг? {ONLY}числом.", str(a * 1000), "easy"
            return f"Сколько секунд в {a} минутах? {ONLY}числом.", str(a * 60), "easy"

        def apples():
            name = r.choice(NAMES)
            gen, _ = r.choice(THINGS)
            a, b, c = r.randint(20, 90), r.randint(5, 19), r.randint(5, 30)
            return (f"У героя по имени {name} было {a} {gen}. Он отдал {b}, а потом получил ещё {c}. "
                    f"Сколько {gen} стало? {ONLY}числом.", str(a - b + c), "easy")

        def equation():
            a, x, b, c = r.randint(2, 9), r.randint(-9, 25), r.randint(1, 30), r.randint(2, 9)
            return (f"Найди x: ({a}*x + {b}) / {c} = {(a * x + b) / c:g}. {ONLY}числом.", str(x), "hard") \
                if (a * x + b) % c == 0 else None

        return [mul, addsub, brackets, remainder, quotient, gcd_task, lcm_task, fractions, average,
                bin_to_dec, dec_to_bin, roman_to_num, num_to_roman, prime_check, digit_sum, sequence,
                rectangle, distance, interest, percent_change, time_add, units, apples, equation]

    funcs = families()
    base, extra = divmod(count, len(funcs))
    for index, func in enumerate(funcs):
        fill(base + (index < extra), func)


def build_logic_extra(add, rng, seen, count):
    fill = filler(add, seen, rng, "logic", "logx", "exact")
    r = rng

    def order():
        size = r.randint(3, 6)
        people = r.sample(NAMES, size)  # people[0] — самый высокий
        dim = r.choice([("выше", "ниже", "самый высокий", "самый низкий"),
                        ("старше", "младше", "самый старший", "самый младший"),
                        ("быстрее", "медленнее", "самый быстрый", "самый медленный")])
        facts = []
        for upper, lower in zip(people, people[1:]):
            facts.append(f"{upper} {dim[0]}, чем {lower}" if r.random() < 0.5 else f"{lower} {dim[1]}, чем {upper}")
        r.shuffle(facts)
        top = r.random() < 0.5
        answer = people[0] if top else people[-1]
        question = f"Кто {dim[2] if top else dim[3]}?"
        return ("Известно: " + "; ".join(facts) + f". {question} Ответь только именем.", answer,
                "easy" if size <= 4 else "medium")

    def nth_place():
        size = r.randint(4, 6)
        people = r.sample(NAMES, size)
        facts = [f"{a} выше, чем {b}" for a, b in zip(people, people[1:])]
        r.shuffle(facts)
        k = r.randint(2, size - 1)
        return ("Известно: " + "; ".join(facts) + f". Кто на {k}-м месте, если считать от самого высокого? "
                "Ответь только именем.", people[k - 1], "hard")

    def queue():
        n = r.randint(8, 40)
        k = r.randint(2, n - 1)
        name = r.choice(NAMES)
        return (f"В очереди {n} {plural(n, 'человек', 'человека', 'человек')}. {name} стоит {k}-м с начала. Каким по счёту {name} стоит с конца? "
                "Ответь только числом.", str(n - k + 1), "medium")

    def between():
        a = r.randint(1, 15)
        b = a + r.randint(2, 15)
        x, y = r.sample(NAMES, 2)
        return (f"{x} стоит в очереди {a}-м, а {y} — {b}-м. Сколько человек стоит между ними? "
                "Ответь только числом.", str(b - a - 1), "medium")

    def weekday_shift():
        today = r.randrange(7)
        n = r.randint(2, 60)
        return (f"Сегодня {DAYS[today]}. Какой день недели будет через {n} "
                f"{plural(n, 'день', 'дня', 'дней')}? Ответь только названием дня.", DAYS[(today + n) % 7], "hard")

    def weekday_back():
        today = r.randrange(7)
        n = r.randint(2, 40)
        return (f"Сегодня {DAYS[today]}. Какой день недели был {n} "
                f"{plural(n, 'день', 'дня', 'дней')} назад? Ответь только названием дня.",
                DAYS[(today - n) % 7], "hard")

    def real_weekday():
        d = date(1990, 1, 1) + timedelta(days=r.randint(0, 12000))
        return (f"Какой день недели был {d.day} {MONTHS_GEN[d.month - 1]} {d.year} года? "
                "Ответь только названием дня.", DAYS[d.weekday()], "hard")

    def ages():
        a, b = r.sample(NAMES, 2)
        diff, base = r.randint(2, 12), r.randint(5, 30)
        years = r.randint(2, 15)
        return (f"{a} старше, чем {b}, на {diff} {plural(diff, 'год', 'года', 'лет')}. "
                f"Сейчас {b} {base} {plural(base, 'год', 'года', 'лет')}. Сколько лет будет {a} через {years} "
                f"{plural(years, 'год', 'года', 'лет')}? Ответь только числом.",
                str(base + diff + years), "medium")

    def extreme():
        nums = r.sample(range(10, 999), r.randint(5, 8))
        which = r.choice(["наибольшее", "наименьшее"])
        value = max(nums) if which == "наибольшее" else min(nums)
        return (f"Какое из чисел {', '.join(map(str, nums))} {which}? Ответь только числом.",
                str(value), "easy")

    def second_largest():
        nums = r.sample(range(10, 999), 6)
        return (f"Назови второе по величине число в списке: {', '.join(map(str, nums))}. Ответь только числом.",
                str(sorted(nums)[-2]), "medium")

    def parity():
        nums = [r.randint(1, 99) for _ in range(r.randint(4, 7))]
        total = sum(nums)
        return (f"Сумма чисел {' + '.join(map(str, nums))} чётная или нечётная? "
                "Ответь только словом «чётная» или «нечётная».", "чётная" if total % 2 == 0 else "нечётная", "medium")

    def count_condition():
        nums = [r.randint(1, 60) for _ in range(r.randint(7, 11))]
        divisor = r.choice([2, 3, 5])
        return (f"Сколько чисел в списке {', '.join(map(str, nums))} делится на {divisor} без остатка? "
                "Ответь только числом.", str(sum(n % divisor == 0 for n in nums)), "medium")

    def months_later():
        m = r.randrange(12)
        n = r.randint(1, 30)
        names = ["январь", "февраль", "март", "апрель", "май", "июнь", "июль", "август", "сентябрь",
                 "октябрь", "ноябрь", "декабрь"]
        return (f"Сейчас {names[m]}. Какой месяц будет через {n} "
                f"{plural(n, 'месяц', 'месяца', 'месяцев')}? Ответь только названием месяца.",
                names[(m + n) % 12], "hard")

    funcs = [order, nth_place, queue, between, weekday_shift, weekday_back, real_weekday, ages,
             extreme, second_largest, parity, count_condition, months_later]
    base, extra = divmod(count, len(funcs))
    for index, func in enumerate(funcs):
        fill(base + (index < extra), func)


def build_json_extra(add, rng, seen, count):
    fill = filler(add, seen, rng, "json", "jsonx", "json")
    r = rng
    HEAD = "Верни только JSON без Markdown"

    def person():
        name, city, age = r.choice(NAMES), r.choice(CITIES), r.randint(16, 80)
        text = r.choice([f"{name}, {age} лет, город {city}", f"Пользователь {name} живёт в городе {city}, ему {age}"])
        return (f'Из текста «{text}» {HEAD.lower()} с ключами "name" (строка), "age" (число), "city" (строка).',
                {"name": name, "age": age, "city": city}, "medium")

    def product():
        title = r.choice(WORDS)
        price = r.randrange(50, 5000, 10)
        stock = r.random() < 0.5
        text = f"Товар «{title}», цена {price} руб., {'есть в наличии' if stock else 'нет в наличии'}"
        return (f'Из текста «{text}» {HEAD.lower()} с ключами "title" (строка), "price" (число), '
                '"in_stock" (true или false).', {"title": title, "price": price, "in_stock": stock}, "medium")

    def event():
        title = r.choice(WORDS).capitalize()
        d = date(2025, 1, 1) + timedelta(days=r.randint(0, 700))
        guests = r.randint(5, 300)
        text = f"{title}: {d.day:02d}.{d.month:02d}.{d.year}, гостей — {guests}"
        return (f'Из текста «{text}» {HEAD.lower()} с ключами "title" (строка), "date" (строка в виде ДД.ММ.ГГГГ), '
                '"guests" (число).', {"title": title, "date": f"{d.day:02d}.{d.month:02d}.{d.year}",
                                      "guests": guests}, "medium")

    def list_sum():
        nums = [r.randint(1, 50) for _ in range(r.randint(3, 6))]
        return (f'{HEAD} с ключами "numbers" (массив чисел {", ".join(map(str, nums))} в этом порядке) '
                'и "sum" (их сумма).', {"numbers": nums, "sum": sum(nums)}, "medium")

    def evens():
        nums = r.sample(range(1, 60), r.randint(5, 8))
        return (f"{HEAD}: массив чётных чисел из списка {', '.join(map(str, nums))} в исходном порядке.",
                [n for n in nums if n % 2 == 0], "medium") if any(n % 2 == 0 for n in nums) else None

    def lengths():
        words = r.sample(WORDS, r.randint(2, 4))
        return (f'{HEAD}: объект, где ключи — слова {", ".join(words)}, а значения — число букв в слове.',
                {w: len(w) for w in words}, "medium")

    def nested():
        name, roles, active = r.choice(NAMES), r.sample(["admin", "editor", "viewer", "guest", "owner"], r.randint(1, 3)), r.random() < 0.5
        return (f'{HEAD}: объект с ключом "user" (объект с ключами "name" = "{name}" и "roles" = массив '
                f'{json.dumps(roles)}) и ключом "active" = {json.dumps(active)}.',
                {"user": {"name": name, "roles": roles}, "active": active}, "hard")

    def invert():
        keys = r.sample(WORDS, 3)
        values = r.sample(range(1, 30), 3)
        text = ", ".join(f"{k}={v}" for k, v in zip(keys, values))
        return (f"Дан словарь: {text}. {HEAD} с обратным словарём: ключи — числа (как строки), значения — слова.",
                {str(v): k for k, v in zip(keys, values)}, "hard")

    def array_records():
        pairs = [(r.choice(NAMES), r.randint(18, 60)) for _ in range(r.randint(2, 3))]
        names = [p[0] for p in pairs]
        if len(set(names)) != len(names):
            return None
        text = "; ".join(f"{n} — {a}" for n, a in pairs)
        return (f'Из списка «{text}» {HEAD.lower()}: массив объектов с ключами "name" и "age" (число), '
                'в том же порядке.', [{"name": n, "age": a} for n, a in pairs], "hard")

    def booleans():
        flags = {w: r.random() < 0.5 for w in r.sample(["wifi", "bluetooth", "gps", "nfc", "usb", "hdmi"], 3)}
        text = ", ".join(f"{k}: {'да' if v else 'нет'}" for k, v in flags.items())
        return (f"Преобразуй «{text}» в JSON-объект со значениями true или false. {HEAD}.",
                flags, "medium")

    def minmax():
        nums = r.sample(range(1, 200), r.randint(4, 7))
        return (f'{HEAD} с ключами "min" и "max" для чисел {", ".join(map(str, nums))}.',
                {"min": min(nums), "max": max(nums)}, "medium")

    funcs = [person, product, event, list_sum, evens, lengths, nested, invert, array_records,
             booleans, minmax]
    base, extra = divmod(count, len(funcs))
    for index, func in enumerate(funcs):
        fill(base + (index < extra), func)


def build_instructions_extra(add, rng, seen, count):
    fill = filler(add, seen, rng, "instructions", "instrx", "exact")
    r = rng

    def reverse():
        w = r.choice(WORDS)
        return f"Напиши слово «{w}» задом наперёд. Ответь только полученным словом.", w[::-1], "medium"

    def upper():
        w = r.choice(WORDS)
        return f"Напиши слово «{w}» заглавными буквами. Ответь только этим словом.", w.upper(), "easy"

    def first_letters():
        ws = r.sample(WORDS, r.randint(3, 5))
        return (f"Выпиши первые буквы слов «{' '.join(ws)}» подряд, без пробелов, строчными. Ответь только буквами.",
                "".join(w[0] for w in ws), "medium")

    def nth_word():
        ws = r.sample(WORDS, r.randint(5, 7))
        k = r.randint(1, len(ws))
        return (f"Какое по счёту слово {k} в строке «{' '.join(ws)}»? Ответь только этим словом.",
                ws[k - 1], "easy")

    def word_count():
        ws = r.sample(WORDS, r.randint(4, 9))
        return f"Сколько слов в строке «{' '.join(ws)}»? Ответь только числом.", str(len(ws)), "easy"

    def repeat():
        w, n = r.choice(WORDS), r.randint(2, 6)
        return (f"Напиши слово «{w}» ровно {n} {plural(n, 'раз', 'раза', 'раз')} через дефис, без пробелов. "
                "Ответь только результатом.", "-".join([w] * n), "medium")

    def sort_desc():
        nums = r.sample(range(1, 100), r.randint(4, 7))
        return ("Отсортируй числа по убыванию и выведи через запятую с пробелом, без пояснений: "
                + ", ".join(map(str, nums)) + ".", ", ".join(map(str, sorted(nums, reverse=True))), "medium")

    def filter_even():
        nums = r.sample(range(1, 100), r.randint(6, 9))
        evens = [n for n in nums if n % 2 == 0]
        if not evens:
            return None
        return ("Оставь только чётные числа в исходном порядке, выведи через запятую с пробелом, без пояснений: "
                + ", ".join(map(str, nums)) + ".", ", ".join(map(str, evens)), "medium")

    def join_words():
        ws = r.sample(WORDS, r.randint(3, 5))
        sep = r.choice([" | ", "; ", " / ", "_"])
        return (f"Соедини слова {', '.join(ws)} в одну строку с разделителем «{sep}» в исходном порядке. "
                "Ответь только результатом.", sep.join(ws), "medium")

    def letter_at():
        w = r.choice(WORDS_NO_YO)
        k = r.randint(1, len(w))
        return f"Какая по счёту буква {k} в слове «{w}»? Ответь только этой буквой.", w[k - 1], "medium"

    def vowel_count():
        w = r.choice(WORDS)
        return (f"Сколько гласных букв в слове «{w}»? Ответь только числом.",
                str(sum(c in VOWELS for c in w)), "hard")

    def length():
        w = r.choice(WORDS)
        return f"Сколько букв в слове «{w}»? Ответь только числом.", str(len(w)), "easy"

    def replace():
        w = r.choice(WORDS)
        old = r.choice([c for c in dict.fromkeys(w)])
        new = r.choice([c for c in "абвгдклмнпрстфх" if c != old])
        return (f"Замени в слове «{w}» все буквы «{old}» на «{new}». Ответь только полученным словом.",
                w.replace(old, new), "hard")

    def last_letter():
        w = r.choice(WORDS)
        return f"Назови последнюю букву слова «{w}». Ответь только буквой.", w[-1], "easy"

    def alphabetical():
        ws = r.sample(WORDS_NO_YO, r.randint(4, 6))
        first = r.random() < 0.5
        return (f"Какое из слов «{', '.join(ws)}» стоит {'первым' if first else 'последним'} по алфавиту? "
                "Ответь только этим словом.", min(ws) if first else max(ws), "medium")

    def count_range():
        a = r.randint(1, 60)
        b = a + r.randint(2, 5)
        return (f"Выведи целые числа от {a} до {b} включительно, каждое с новой строки, без пояснений.",
                "\n".join(str(i) for i in range(a, b + 1)), "medium")

    def swap_case_pair():
        w1, w2 = r.sample(WORDS, 2)
        return (f"Поменяй местами слова «{w1}» и «{w2}». Ответь только двумя словами через пробел.",
                f"{w2} {w1}", "easy")

    funcs = [reverse, upper, first_letters, nth_word, word_count, repeat, sort_desc, filter_even,
             join_words, letter_at, vowel_count, length, replace, last_letter, alphabetical,
             count_range, swap_case_pair]
    base, extra = divmod(count, len(funcs))
    for index, func in enumerate(funcs):
        fill(base + (index < extra), func)


def build_scaled(add, rng, seen, total_needed):
    """Распределить остаток по четырём генерируемым категориям."""
    weights = [("math", 0.30), ("logic", 0.22), ("json", 0.22), ("instructions", 0.26)]
    counts = {name: int(total_needed * w) for name, w in weights}
    counts["instructions"] += total_needed - sum(counts.values())
    build_math_extra(add, rng, seen, counts["math"])
    build_logic_extra(add, rng, seen, counts["logic"])
    build_json_extra(add, rng, seen, counts["json"])
    build_instructions_extra(add, rng, seen, counts["instructions"])
    return counts
