"""注册表：名字 → 实现（ADR 0014）。

可扩展的地方（比如数据的各种格式）不写 if/elif 分派，而是让每个实现用装饰器把自己登记进一张表，
流程代码只按名字查表。加一种实现只新增一个文件，不改动已有的代码。

    SHAPES = Registry("形状")

    @SHAPES.register("circle", description="圆形")
    def draw_circle(size): ...

    draw = SHAPES.get("circle")   # 写错名字时，错误提示会给出最相近的名字

第一版：名字检查、重名报错、查不到时提示。第二版（D3）：可配置的参数只写在函数签名 * 之后，
配置按签名校验、模板从签名生成，参数的定义、默认值、类型都只写一处。第三版（D4）：注册项可以带附加信息
（例如检查项的代价和关口）；按配置挑选、停用必须写原因；聚合执行，一项出错只影响自己；逐个模块隔离导入；
配置与代码对账。它不含任何业务知识，所以放在基础层。
"""

from __future__ import annotations

import difflib
import importlib
import importlib.util
import inspect
import logging
import pkgutil
import types
import typing
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, TypeVar

from pitchside_ads.common.errors import ConfigError, NotRegisteredError
from pitchside_ads.common.naming import check_name

F = TypeVar("F", bound=Callable[..., Any])
logger = logging.getLogger(__name__)
SELECT_KEYS = ("enabled", "params", "reason")  # 按配置挑选时，每一项允许写的字段


@dataclass(frozen=True)
class Entry:
    """注册表里的一项。

    Attributes:
        name: 登记的名字，例如 "voc"。
        obj: 登记的实现（函数）。
        description: 一句话说明，列出可选项时显示。
        origin: 定义位置，例如 "shapes.draw_circle（第 23 行）"。
        meta: 附加信息，例如检查项的代价、关口（第三版）。
    """

    name: str
    obj: Callable[..., Any]
    description: str
    origin: str
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Outcome:
    """聚合执行时一项的结果：正常时有 value，出错时有 error（一句话的说明）。"""

    name: str
    value: Any = None
    error: str = ""

    @property
    def ok(self) -> bool:
        """是否正常完成。"""
        return not self.error


@dataclass(frozen=True)
class Selection:
    """按配置挑选的结果。

    Attributes:
        chosen: 启用的项：(名字, 补齐默认值的参数)，按名字排序。
        skipped: 停用的项 → 停用原因。
    """

    chosen: list[tuple[str, dict[str, Any]]]
    skipped: dict[str, str]


REQUIRED = inspect.Parameter.empty  # 没有默认值的参数：配置里必须写


@dataclass(frozen=True)
class Param:
    """注册项的一个可配置参数：写在函数签名 * 之后的关键字参数。

    Attributes:
        name: 参数名。
        annotation: 类型标注，就是这个参数在配置里的类型。
        default: 默认值，就是配置的默认值；没有默认值时为 REQUIRED。
    """

    name: str
    annotation: Any
    default: Any

    @property
    def required(self) -> bool:
        """配置里是否必须写。"""
        return self.default is REQUIRED

    @property
    def type_text(self) -> str:
        """类型写给人看的样子，例如 tuple[float, float, float]。"""
        text = (
            self.annotation.__name__ if isinstance(self.annotation, type) else str(self.annotation)
        )
        return text.replace("typing.", "")


class Registry:
    """一张“名字 → 实现”的表。

    Args:
        kind: 这张表登记的是什么，用在错误信息里，例如 "读取器"。
        mode: 执行模式。"fail_fast"（流水线执行，默认）：出错就停；"collect"（聚合执行）：
            每一项都执行，一项出错只记下错误，不影响其余各项，最后一次报全。

    Attributes:
        broken: 导入失败的模块 → 原因。隔离导入时，坏掉的模块只让它自己的实现不可用。
    """

    def __init__(self, kind: str, *, mode: str = "fail_fast") -> None:
        if mode not in ("fail_fast", "collect"):
            raise ValueError(f"执行模式只能是 fail_fast 或 collect，不能是 {mode}")
        self.kind = kind
        self.mode = mode
        self.broken: dict[str, str] = {}
        self._entries: dict[str, Entry] = {}

    def register(self, name: str, *, description: str, **meta: Any) -> Callable[[F], F]:
        """装饰器：把被装饰的函数（或类）登记为 name。被装饰的对象原样返回，照常可以直接使用。

        Args:
            name: 名字，必须符合命名规则（小写字母、数字、- 和 _）。
            description: 一句话说明，不能为空。
            **meta: 附加信息，原样存进 Entry.meta，例如 cost="light"。

        Raises:
            InvalidNameError: 名字不合法。
            ValueError: 说明为空；或者这个名字已经被另一处代码登记过（错误信息里给出两处位置）。
        """
        check_name(name, f"{self.kind}名")
        if not description.strip():
            raise ValueError(f"{self.kind}“{name}”缺少说明：register 必须写 description")

        def decorator(obj: F) -> F:
            origin = _origin(obj)
            old = self._entries.get(name)
            # 同一处代码重复执行（比如重新导入）不算重名
            if old is not None and old.origin != origin:
                raise ValueError(
                    f"{self.kind}“{name}”被登记了两次：\n  第一处：{old.origin}\n  第二处：{origin}"
                )
            self._entries[name] = Entry(name, obj, description.strip(), origin, dict(meta))
            return obj

        return decorator

    def get(self, name: str) -> Callable[..., Any]:
        """按名字取出实现。

        Raises:
            NotRegisteredError: 没有这个名字。提示里列出全部可选项，能猜到时给出最相近的名字。
        """
        return self.entry(name).obj

    def entry(self, name: str) -> Entry:
        """按名字取出完整的一项（实现、说明、定义位置）。

        Raises:
            NotRegisteredError: 没有这个名字。
        """
        if name in self._entries:
            return self._entries[name]
        names = self.names()
        # 拼错一两个字母也能猜到
        close = difflib.get_close_matches(str(name), names, n=1, cutoff=0.6)
        choices = "、".join(names) if names else "（还没有任何登记）"
        guess = f"是不是想写 {close[0]}？" if close else ""
        raise NotRegisteredError(
            f"没有名为“{name}”的{self.kind}", hint=f"{guess}可选的有：{choices}"
        )

    def names(self) -> list[str]:
        """全部名字，按字母排序。"""
        return sorted(self._entries)

    def entries(self) -> list[Entry]:
        """全部登记项，按名字排序。"""
        return [self._entries[n] for n in self.names()]

    def params(self, name: str) -> list[Param]:
        """注册项的可配置参数：函数签名里 * 之后的关键字参数，按签名里的顺序。

        * 之前的参数由平台传入（例如样本列表），不归配置管。
        """
        obj = self.get(name)
        # 登记的是类时，参数在 __init__ 的签名里
        target = obj.__init__ if inspect.isclass(obj) else obj
        # 把 from __future__ import annotations 下的字符串标注解析成类型
        hints = typing.get_type_hints(target)
        return [
            Param(p.name, hints.get(p.name, Any), p.default)
            for p in inspect.signature(target).parameters.values()
            if p.kind is inspect.Parameter.KEYWORD_ONLY
        ]

    def check_params(
        self, name: str, given: Mapping[str, Any] | None, *, where: str
    ) -> dict[str, Any]:
        """按函数签名校验配置里写的参数，补上默认值，返回调用时要传的全部参数。

        Args:
            name: 注册项的名字。
            given: 配置里写的参数，可以为 None（全部用默认值）。
            where: 出错时告诉用户是哪个文件的哪一段，例如 "configs/datasets/helmet.yaml › split.params"。

        Raises:
            NotRegisteredError: 没有这个名字。
            ConfigError: 参数名不认识（提示相近的名字）、缺少必需的参数、类型不对。
        """
        params = {p.name: p for p in self.params(name)}
        given = dict(given or {})
        for key in given:
            if key not in params:
                choices = list(params)
                close = difflib.get_close_matches(str(key), choices, n=1, cutoff=0.6)
                guess = f"是不是想写 {close[0]}？" if close else ""
                listing = f"可写的参数有：{'、'.join(choices)}" if choices else "它没有可配置的参数"
                raise ConfigError(
                    f"{where}：{self.kind}“{name}”没有参数“{key}”", hint=guess + listing
                )
        result: dict[str, Any] = {}
        for p in params.values():
            if p.name in given:
                result[p.name] = _convert(
                    given[p.name], p.annotation, f"{where} › {p.name}", p.type_text
                )
            elif p.required:
                raise ConfigError(
                    f"{where}：缺少参数“{p.name}”",
                    hint=f"{self.kind}“{name}”要求写上 {p.name}（{p.type_text}）",
                )
            else:
                result[p.name] = p.default
        return result

    def template(self, name: str) -> dict[str, Any]:
        """从函数签名生成参数模板：参数名 → 默认值；必须写的参数值为 None。"""
        return {p.name: None if p.required else p.default for p in self.params(name)}

    def missing(self, name: str) -> list[str]:
        """注册项声明的可选依赖（meta 里的 requires）中，当前环境没有安装的那些。

        可选的第三方库在实现的函数内部才导入，并用 requires 声明；这里只查“装没装”，不真的导入，
        所以缺了某个库时，只有依赖它的那一项不可用，其余照常（SRS IF-PLG-03）。
        """
        return [
            pkg
            for pkg in self.entry(name).meta.get("requires", ())
            if importlib.util.find_spec(pkg) is None
        ]

    def select(self, config: Mapping[str, Any] | None, *, where: str) -> Selection:
        """按配置挑选启用的项（第三版）。

        配置是“名字 → {enabled, params, reason}”的映射，例如
        ``{"boxes": {"params": {"min_size": 2}}, "sizes": {"enabled": False, "reason": "尺寸恒定"}}``。
        配置里没写的项照常启用，参数取默认值；配置为 None 时全部启用。

        Raises:
            ConfigError: 名字不认识（提示相近的名字）、字段写错、参数不对、停用却没写原因。
        """
        config = dict(config or {})
        for key in config:
            if key not in self._entries:
                raise ConfigError(
                    f"{where} › {key}：没有这个{self.kind}", hint=_suggest(key, self.names())
                )
        chosen, skipped = [], {}
        for name in self.names():
            item = config.get(name) or {}
            if not isinstance(item, Mapping):
                raise ConfigError(
                    f"{where} › {name}：应当是一组字段",
                    hint="写成 {params: {...}}，或者 {enabled: false, reason: ...}",
                )
            for key in item:
                if key not in SELECT_KEYS:
                    raise ConfigError(
                        f"{where} › {name}.{key}：不认识这个字段", hint=_suggest(key, SELECT_KEYS)
                    )
            if item.get("enabled", True) is False:
                reason = str(item.get("reason") or "").strip()
                if not reason:
                    raise ConfigError(
                        f"{where} › {name}：停用必须写原因",
                        hint="加上 reason: …，半年后看报告的人才知道当时为什么关",
                    )
                skipped[name] = reason
                continue
            chosen.append(
                (
                    name,
                    self.check_params(name, item.get("params"), where=f"{where} › {name}.params"),
                )
            )
        return Selection(chosen, skipped)

    def reconcile(self, config: Mapping[str, Any] | None, *, where: str) -> list[str]:
        """配置与代码对账：逐项检查，把发现的问题全部列出来（不在第一个问题处停下）。"""
        problems = []
        for key, item in dict(config or {}).items():
            try:
                self.select({key: item}, where=where)
            except ConfigError as exc:
                problems.append(f"{exc.message}（{exc.hint}）")
        return problems

    def call(self, name: str, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Outcome:
        """按这张表的执行模式调用一项。

        聚合执行（collect）时，出错只记下错误（堆栈写进日志），返回带 error 的 Outcome，其余各项照常执行；
        流水线执行（fail_fast）时，错误原样抛出，整体停止。只拦普通错误：按 Ctrl+C 照常停止整个程序。
        """
        if self.mode == "fail_fast":
            return Outcome(name, fn(*args, **kwargs))
        try:
            return Outcome(name, fn(*args, **kwargs))
        except Exception as exc:
            logger.exception("%s“%s”自身出错，其余各项不受影响", self.kind, name)
            return Outcome(name, error=f"{type(exc).__name__}: {exc}")

    def __contains__(self, name: object) -> bool:
        return name in self._entries

    def __len__(self) -> int:
        return len(self._entries)


def _convert(value: Any, annotation: Any, where: str, type_text: str) -> Any:
    """按类型标注检查并转换配置里的一个值（YAML 读出来的列表转成元组、整数转成小数等）。"""
    origin, args = typing.get_origin(annotation), typing.get_args(annotation)

    def wrong(hint: str = "按函数签名里的类型填写") -> ConfigError:
        return ConfigError(f"{where}：应为 {type_text}，实际是 {value!r}", hint=hint)

    if annotation is Any:
        return value
    if origin is Literal:
        if value not in args:
            choices = [str(a) for a in args]
            close = difflib.get_close_matches(str(value), choices, n=1, cutoff=0.6)
            guess = f"是不是想写 {close[0]}？" if close else ""
            raise wrong(f"{guess}可选的有：{'、'.join(choices)}")
        return value
    if origin in (typing.Union, types.UnionType):  # 例如 str | None
        if value is None and type(None) in args:
            return None
        for arg in (a for a in args if a is not type(None)):
            try:
                return _convert(value, arg, where, type_text)
            except ConfigError:
                continue
        raise wrong()
    if annotation is bool:  # bool 是 int 的子类，必须先判断
        if not isinstance(value, bool):
            raise wrong("写 true 或 false")
        return value
    if annotation is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise wrong()
        return value
    if annotation is float:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise wrong()
        return float(value)
    if annotation is str:
        if not isinstance(value, str):
            raise wrong()
        return value
    if origin in (tuple, list):
        if not isinstance(value, list | tuple):
            raise wrong("写成 [a, b, c] 这样的列表")
        if origin is tuple and not (len(args) == 2 and args[1] is Ellipsis):
            if len(value) != len(args):
                raise wrong(f"应有 {len(args)} 项")
            items = [_convert(v, a, where, type_text) for v, a in zip(value, args, strict=True)]
        else:
            item_type = args[0] if args else Any
            items = [_convert(v, item_type, where, type_text) for v in value]
        return tuple(items) if origin is tuple else items
    return value  # 不认识的类型：原样交给实现自己检查


def _origin(obj: Callable[..., Any]) -> str:
    """函数的定义位置：模块、名字和行号。重名时据此判断是不是同一处代码。"""
    code = getattr(obj, "__code__", None)
    line = f"（第 {code.co_firstlineno} 行）" if code else ""
    return f"{obj.__module__}.{getattr(obj, '__qualname__', repr(obj))}{line}"


def import_all(package: str, *, into: Registry | None = None) -> list[str]:
    """导入一个包下面的全部模块，让它们用装饰器把自己登记进表，返回成功导入的模块名。

    这样加一种实现只要在包里新增一个文件，不需要回来改任何“导入清单”。

    Args:
        package: 包名，例如 "pitchside_ads.data.convert.readers"。
        into: 给出时逐个模块隔离导入（第三版）：某个模块导入失败（比如它依赖的第三方库没装），
            只记进 into.broken，其余模块照常导入；不给时导入失败直接报错。
    """
    pkg = importlib.import_module(package)
    names = sorted(f"{package}.{info.name}" for info in pkgutil.iter_modules(pkg.__path__))
    imported = []
    for name in names:
        if into is None:
            importlib.import_module(name)
        else:
            previous = into._entries.copy()
            try:
                importlib.import_module(name)
            except Exception as exc:
                # 模块可能在执行装饰器之后才抛错，撤回这次导入的部分注册。
                into._entries = previous
                into.broken[name] = f"{type(exc).__name__}: {exc}"
                logger.warning("模块 %s 导入失败，其中的%s不可用：%s", name, into.kind, exc)
                continue
        imported.append(name)
    return imported


def _suggest(value: Any, choices: Any) -> str:
    """给出相近的写法，并列出全部可选项。"""
    choices = list(choices)
    close = difflib.get_close_matches(str(value), choices, n=1, cutoff=0.6)
    guess = f"是不是想写 {close[0]}？" if close else ""
    return f"{guess}可选的有：{'、'.join(choices)}"
