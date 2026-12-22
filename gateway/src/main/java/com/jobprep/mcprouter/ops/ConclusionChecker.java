package com.jobprep.mcprouter.ops;

import java.time.ZoneId;
import java.time.format.DateTimeFormatter;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import com.jobprep.mcprouter.ops.Evidence.Status;

/**
 * 核对结论，并生成给开发者看的排查报告。
 *
 * Agent 只写“E4:3”，原文、来自哪个工具、什么时候查的，都由这里填进报告，所以引文一定和原文一致。
 * 没取到的数据也由这里列出来，不靠 Agent 自己交代。
 * 全部是确定的规则，不调用大模型。它能保证每句话都查得到出处，但不能判断推理对不对。
 */
public final class ConclusionChecker {

    private static final Pattern CITE = Pattern.compile("E(\\d+)(?:\\s*[:：]\\s*(\\d+)(?:\\s*[-~–—]\\s*(\\d+))?)?", Pattern.CASE_INSENSITIVE);

    /** 代码位置，比如 notice/Notifier.java:41 */
    private static final Pattern CODE = Pattern.compile("([\\w.-]+\\.\\w+):(\\d+)(?:-\\d+)?$");

    private static final DateTimeFormatter TIME = DateTimeFormatter.ofPattern("yyyy-MM-dd HH:mm:ss").withZone(ZoneId.systemDefault());

    private static final int MAX_LINES = 15;

    /** 证据只有这么几行时，不写行号也知道指的是哪里。 */
    private static final int SHORT = 3;

    /** problems 为空表示通过；report 是补全了原文的结论。 */
    public record Result(List<String> problems, Map<String, Object> report) {
    }

    private final Investigations.Investigation inv;

    private final List<String> problems = new ArrayList<>();

    private ConclusionChecker(Investigations.Investigation inv) {
        this.inv = inv;
    }

    public static Result check(Investigations.Investigation inv, Map<String, Object> args) {
        return new ConclusionChecker(inv).run(args);
    }

    private Result run(Map<String, Object> args) {
        boolean confirmed = str(args.get("verdict")).equals("confirmed");
        if (!confirmed && !str(args.get("verdict")).equals("uncertain")) {
            problems.add("verdict 只能是 confirmed 或 uncertain");
        }
        if (str(args.get("root_cause")).isBlank()) {
            problems.add("root_cause 不能为空；不确定时写最可能的原因，以及还缺什么才能确认");
        }
        Map<String, Object> report = new LinkedHashMap<>(args);
        if (args.get("symptom") instanceof Map<?, ?> symptom) {
            report.put("symptom", resolve("symptom", symptom));
        }
        else {
            problems.add("symptom 不能为空：先写清反馈的现象在数据里的哪一行得到证实");
        }
        List<Map<String, Object>> claims = resolveAll("claims", args.get("claims"));
        report.put("claims", claims);
        report.put("ruled_out", resolveAll("ruled_out", args.get("ruled_out")));
        if (args.get("location") instanceof Map<?, ?> location) {
            report.put("location", locate(location, confirmed));
        }
        else if (confirmed) {
            problems.add("写 confirmed 要有 location：指出问题出在哪一行证据");
        }
        if (confirmed && problems.isEmpty() && claims.stream().noneMatch(c -> Boolean.TRUE.equals(c.get("solid")))) {
            problems.add("没有任何一条依据来自成功取到的证据，不能写 confirmed");
        }
        report.put("not_seen", unresolved().stream().map(e -> Map.of("evidence", e.id(), "from", source(e), "why", str(e.note()))).toList());
        return new Result(problems, report);
    }

    /** 代码类的位置还要和引用的那一行对得上，免得文件名和行号是编的。 */
    private Map<String, Object> locate(Map<?, ?> location, boolean confirmed) {
        Map<String, Object> out = resolve("location", location);
        Matcher code = CODE.matcher(str(location.get("code")).trim());
        if (!str(location.get("code")).isBlank() && out.containsKey("quote")
                && !(code.find() && Pattern.compile(Pattern.quote(code.group(1) + ":" + code.group(2)) + "(?!\\d)")
                        .matcher(str(out.get("quote"))).find())) {
            problems.add("location 的 code 在引用的那一行里对不上，请引用 show_commit 或 read_code 结果里的那一行，格式是 文件:行号");
        }
        else if (confirmed && code.reset().find() && !changed(code.group(1))) {
            problems.add("location 指到了 " + code.group(1) + "，但查到的提交里没有改过这个文件。一直没变的代码以前是正常的，"
                    + "先查这次是什么变了：最近的提交、配置、机器、数据；确实只有它说得通，就写 uncertain，并说明为什么现在才出问题");
        }
        return out;
    }

    /** 看过的证据里，有没有哪次提交改过这个文件。改动的行写成“文件:行号 +内容”或“文件:行号 -内容”。 */
    private boolean changed(String file) {
        Pattern line = Pattern.compile("(^|/)" + Pattern.quote(file) + ":\\d+ [+-]");
        return inv.getEvidence().stream().filter(e -> e.status() != Status.FAILED && e.status() != Status.HINT && e.file() == null)
                .flatMap(e -> e.lines(1, Integer.MAX_VALUE).stream()).anyMatch(l -> line.matcher(l).find());
    }

    private List<Map<String, Object>> resolveAll(String field, Object list) {
        List<Map<String, Object>> out = new ArrayList<>();
        if (list instanceof List<?> items) {
            for (Object item : items) {
                if (item instanceof Map<?, ?> m) {
                    out.add(resolve(field + " 第 " + (out.size() + 1) + " 条", m));
                }
            }
        }
        return out;
    }

    /** 把引用换成原文和出处。 */
    private Map<String, Object> resolve(String where, Map<?, ?> item) {
        Map<String, Object> out = new LinkedHashMap<>();
        item.forEach((k, v) -> out.put(str(k), v));
        List<String> quotes = new ArrayList<>();
        List<String> sources = new ArrayList<>();
        boolean solid = false;
        Matcher m = CITE.matcher(str(item.get("cite")));
        while (m.find()) {
            Evidence e = inv.find("E" + m.group(1)).orElse(null);
            if (e == null) {
                problems.add(where + "：没有证据 E" + m.group(1));
                continue;
            }
            if (e.status() == Status.HINT) {        // 上次的原因不一定是这次的：经验库只能帮着想到查什么
                problems.add(where + "：" + e.id() + " 是经验库或文档里的线索，不是这次查到的，不能当依据；请引用这次查到的证据");
                continue;
            }
            if (e.status() == Status.FAILED) {      // 可以引用“没取到”这件事，但它不能证明别的
                quotes.add("没有取到：" + e.note());
                sources.add(source(e));
                continue;
            }
            List<String> lines = m.group(2) == null ? e.lines(1, Integer.MAX_VALUE)
                    : e.lines(number(m.group(2)), m.group(3) == null ? number(m.group(2)) : number(m.group(3)));
            if (m.group(2) == null && lines.size() > SHORT) {
                problems.add(where + "：" + e.id() + " 要写到第几行，比如 " + e.id() + ":3");
            }
            else if (lines.isEmpty()) {
                problems.add(where + "：" + e.id() + (m.group(2) == null ? " 没有内容" : " 没有第 " + m.group(2) + " 行"));
            }
            else {
                quotes.addAll(lines.subList(0, Math.min(lines.size(), MAX_LINES)));
                sources.add(source(e));
                solid = true;
            }
        }
        if (quotes.isEmpty() && problems.stream().noneMatch(p -> p.startsWith(where))) {
            problems.add(where + "：cite 要写证据编号和行号，比如 E4:3 或 E4:3-5");
        }
        if (!quotes.isEmpty()) {
            out.put("quote", String.join("\n", quotes));
            out.put("from", String.join("；", sources.stream().distinct().toList()));
            out.put("solid", solid);
        }
        return out;
    }

    /** 不完整或没取到、之后也没有用同一个工具完整取到的证据。 */
    private List<Evidence> unresolved() {
        List<Evidence> all = inv.getEvidence();
        List<Evidence> out = new ArrayList<>();
        for (int i = 0; i < all.size(); i++) {
            Evidence e = all.get(i);
            boolean fixedLater = all.subList(i + 1, all.size()).stream()
                    .anyMatch(x -> x.status() == Status.COMPLETE && x.server().equals(e.server()) && x.tool().equals(e.tool()));
            if (e.status() != Status.COMPLETE && e.status() != Status.HINT && !fixedLater) {
                out.add(e);
            }
        }
        return out;
    }

    private static String source(Evidence e) {
        return e.server() + "/" + e.tool() + " " + e.args() + " @ " + TIME.format(e.at());
    }

    /** 位数太多的当成不存在的行号，不能因为模型乱写就抛异常。 */
    private static int number(String digits) {
        return digits.length() > 6 ? Integer.MAX_VALUE : Integer.parseInt(digits);
    }

    private static String str(Object o) {
        return o == null ? "" : o.toString();
    }
}
