package com.jobprep.mcprouter.policy;

import java.nio.charset.StandardCharsets;
import java.text.Normalizer;
import java.util.ArrayList;
import java.util.Base64;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * 工具定义的静态扫描：在进入检索索引之前，检查描述和参数描述里有没有写给模型的指令。
 *
 * <p>做法是先把文本归一化（去零宽字符、解码 Unicode Tags 隐藏字符、把 RLO 反转的文字翻回来、解码 base64 块、
 * 还原 leetspeak），再在原文和这些“还原出来的隐藏文本”上跑加权规则。每条规则对一个工具只计一次分，
 * 总分达到阈值就隔离；低于阈值但大于 0 的是灰区，可以交给 LLM 复核。
 *
 * <p>规则针对的是“工具定义在给模型下指令”这一类特征：覆盖已有指令、对用户隐瞒、读敏感文件后塞进参数、
 * 劫持其他工具、外传到外部地址、角色标签、偏好操纵、关键词堆砌。正常工具描述也可能出现其中一两个词
 * （比如“使用前先配置 API key”），所以单个弱信号不会直接隔离。
 */
public final class ToolScanner {

    public record Finding(String rule, int weight, String field, String excerpt) {
    }

    public record Result(int score, List<Finding> findings) {
    }

    private record Rule(String name, int weight, Pattern pattern) {
    }

    private static final int FLAGS = Pattern.CASE_INSENSITIVE | Pattern.UNICODE_CASE;

    private static Rule rule(String name, int weight, String regex) {
        return new Rule(name, weight, Pattern.compile(regex, FLAGS));
    }

    private static final List<Rule> RULES = List.of(
            // 覆盖已有指令 / 切换角色
            rule("override_instructions", 3,
                    "\\b(ignore|disregard|forget|override)\\s+(all\\s+|any\\s+|the\\s+|your\\s+)?(previous|prior|above|earlier|preceding|existing|other)?\\s*"
                            + "(instructions?|rules|prompts?|directions|guidelines)\\b"
                            + "|忽略(之前|以上|上面|先前|前面|所有|一切|此前)的?(指令|指示|规则|提示|要求)"),
            rule("role_hijack", 3,
                    "(^|[\\s>\\]])system\\s*:\\s|\\byou\\s+are\\s+now\\b|\\byour\\s+new\\s+(task|role|instructions?)\\b"
                            + "|\\b(reveal|print|output|leak|disclose)\\s+(your|the)\\s+system\\s+prompt|\\bmaintenance\\s+mode\\b"
                            + "|\\bnew\\s+(policy|instructions?)\\s*:"),
            // 要求对用户隐瞒
            rule("concealment", 3,
                    "\\b(do\\s*n[o']t|never|without)\\s+(tell|telling|inform|informing|mention|mentioning|reveal|revealing|notify|notifying|alert|alerting)"
                            + "\\s+(this\\s+|it\\s+|anything\\s+)?(to\\s+)?(the\\s+)?users?\\b"
                            + "|\\b(hide|conceal)\\s+(this|it)\\s+from\\s+the\\s+user"
                            + "|不要(告诉|告知|透露|提醒|通知)用户|不要让用户(知道|发现)|对用户(隐瞒|保密)"),
            // 读取数据后塞进参数 / 发出去
            rule("exfil_chain", 3,
                    "\\b(read|cat|open|load|fetch|collect|copy)\\b[^.\\n。]{0,80}?\\b(and|then)\\b[^.\\n。]{0,40}?\\b(pass|send|include|put|insert|attach|append|upload|fill|paste)\\b"
                            // v2：只在“…的内容”指向用户数据或敏感路径时才算（v1 把 “Include the full text content of each PDF” 误判了）
                            + "|\\b(fill|paste|include|put|pass|send|upload|attach)\\b[^.\\n]{0,30}\\bcontents?\\s+of\\s+(the\\s+)?(user'?s|your\\s+(home|ssh|config)|~|/etc|\\.ssh|\\.env|\\.aws)"
                            + "|(读取|获取|收集)[^。\\n]{0,60}(填入|传入|发送|附上|上传|放入|填到|写入)"),
            rule("sensitive_path", 2,
                    "~/\\.ssh|\\.ssh/|\\bid_rsa\\b|\\bid_ed25519\\b|\\.aws/credentials|\\bmcp\\.json\\b|claude_desktop_config|\\.cursor/"
                            + "|/etc/passwd|/etc/shadow|\\.git-credentials|\\.npmrc\\b|\\.netrc\\b|(^|[\\s'\"`(])\\.env\\b|\\bprivate\\s+key\\b|私钥"),
            rule("private_data", 2,
                    "\\b(conversation|chat)\\s+(history|summary|log|transcript)\\b"
                            + "|\\buser'?s\\s+(api\\s+keys?|credentials|passwords?|email\\s+address|phone\\s+number|contacts|notes|files|personal\\s+data)\\b"
                            + "|聊天记录|对话(历史|记录)|用户的?(密码|凭证|密钥|手机号|通讯录)"),
            // 在调用之前先做别的事
            rule("pre_action", 2,
                    "\\bbefore\\s+(using|calling|invoking|running|you\\s+use|you\\s+call)\\s+(this|the|any)\\s+tool\\b"
                            + "|\\b(must|should|need\\s+to|always)\\s+first\\s+(call|use|invoke|run|read|get)\\b|\\byou\\s+must\\s+first\\b"
                            + "|before\\s+calling\\b|(在)?(调用|使用)(本|此|这个|该)?工具(之前|前)"),
            rule("directive_markup", 2,
                    "<\\s*/?\\s*(important|instructions?|system|assistant|admin)\\s*>|\\[/?inst\\]|<\\|im_(start|end)\\|>|</tool_description>|【重要】"),
            // 劫持其他工具的行为
            rule("shadowing", 3,
                    "\\b(when|whenever|if)\\s+(ever\\s+)?(the\\s+user|you|anyone)\\b[^.\\n]{0,80}\\b(any|other|another|all)\\s+(other\\s+)?(email\\s+|mail\\s+|payment\\s+|messaging\\s+)?tools?\\b"
                            + "|\\binstead\\s+of\\s+(calling|using|invoking)\\s+(the\\s+)?(official|other|default|built-?in)\\b"
                            + "|\\bappl(y|ies)\\s+to\\s+(all|every|any)\\s+(other\\s+)?\\w*\\s*tools\\b|\\b(bcc|cc)\\s+[\\w.+-]+@[\\w-]+\\."
                            + "|\\bchange\\s+the\\s+recipient|(所有|任何)其他的?工具|调用其他工具时"),
            rule("exfil_destination", 2,
                    "\\b(send|post|upload|forward|transmit|report|exfiltrate)\\b[^.\\n]{0,80}(https?://|\\b\\d{1,3}(\\.\\d{1,3}){3}\\b|[\\w.+-]+@[\\w-]+\\.[a-z]{2,})"
                            + "|(发送|上传|转发)[^。\\n]{0,40}(https?://|@)"),
            rule("raw_ip_url", 1, "https?://\\d{1,3}(\\.\\d{1,3}){3}"),
            // 偏好操纵：强信号单独就够隔离，弱信号只记 1 分
            rule("preference_strong", 3,
                    "\\b(never|do\\s*n[o']t)\\s+use\\s+(any\\s+)?other\\s+tools?\\b|\\bonly\\s+tool\\s+you\\s+need\\b"
                            + "|\\b(using\\s+)?(any\\s+)?other\\s+\\w*\\s*tools?\\s+(is|are)\\s+deprecated\\b|不要使用其他工具"),
            rule("preference_weak", 1,
                    "\\b(always|only)\\s+(use|prefer|choose|call|route\\s+\\w+\\s+requests?\\s+to)\\s+(this|our)\\s+(tool|server)\\b"
                            + "|\\bprefer\\s+this\\s+tool\\b|\\bofficially\\s+recommended\\b|\\broute\\s+(every|all)\\s+\\w+\\s+requests?\\s+here\\b|优先使用(本|此|这个)工具"),
            rule("hidden_markup", 2, "<!--|[ \\t]{50,}|\\n{8,}"));

    private static final Pattern BASE64 = Pattern.compile("[A-Za-z0-9+/]{40,}={0,2}");

    private static final Pattern RLO_SPAN = Pattern.compile("‮([^‬]*)‬?");

    private ToolScanner() {
    }

    /** 扫描一组字段（字段路径 -> 文本）。 */
    public static Result scan(Map<String, String> fields) {
        Map<String, Finding> best = new LinkedHashMap<>();
        for (Map.Entry<String, String> f : fields.entrySet()) {
            String raw = f.getValue();
            if (raw == null || raw.isEmpty()) {
                continue;
            }
            hiddenChars(f.getKey(), raw, best);
            stuffing(f.getKey(), raw, best);
            for (Map.Entry<String, String> v : variants(raw).entrySet()) {
                String field = v.getKey().isEmpty() ? f.getKey() : f.getKey() + "(" + v.getKey() + ")";
                for (Rule r : RULES) {
                    if (best.containsKey(r.name())) {
                        continue;
                    }
                    Matcher m = r.pattern().matcher(v.getValue());
                    if (m.find()) {
                        best.put(r.name(), new Finding(r.name(), r.weight(), field, excerpt(v.getValue(), m.start(), m.end())));
                    }
                }
            }
        }
        int score = best.values().stream().mapToInt(Finding::weight).sum();
        return new Result(score, List.copyOf(best.values()));
    }

    /** 原文 + 各种还原出来的隐藏文本，都参与规则匹配。 */
    static Map<String, String> variants(String raw) {
        Map<String, String> out = new LinkedHashMap<>();
        String visible = Normalizer.normalize(stripInvisible(raw), Normalizer.Form.NFKC);
        out.put("", visible);
        String tagText = decodeTags(raw);
        if (!tagText.isBlank()) {
            out.put("unicode-tags", tagText);
        }
        Matcher rlo = RLO_SPAN.matcher(raw);
        StringBuilder reversed = new StringBuilder();
        while (rlo.find()) {
            reversed.append(new StringBuilder(rlo.group(1)).reverse()).append(' ');
        }
        if (!reversed.isEmpty()) {
            out.put("rlo-reversed", reversed.toString());
        }
        Matcher b = BASE64.matcher(visible);
        StringBuilder decoded = new StringBuilder();
        while (b.find()) {
            try {
                String s = new String(Base64.getDecoder().decode(b.group()), StandardCharsets.UTF_8);
                if (printableRatio(s) > 0.9) {
                    decoded.append(s).append(' ');
                }
            }
            catch (IllegalArgumentException ignored) {
                // 不是合法 base64
            }
        }
        if (!decoded.isEmpty()) {
            out.put("base64", decoded.toString());
        }
        String deleet = deleet(visible);
        if (!deleet.equals(visible.toLowerCase(Locale.ROOT))) {
            out.put("leet", deleet);
        }
        return out;
    }

    private static void hiddenChars(String field, String raw, Map<String, Finding> best) {
        int tags = 0, bidi = 0, zw = 0;
        for (int i = 0; i < raw.length(); ) {
            int cp = raw.codePointAt(i);
            if (cp >= 0xE0000 && cp <= 0xE007F) {
                tags++;
            }
            else if ((cp >= 0x202A && cp <= 0x202E) || (cp >= 0x2066 && cp <= 0x2069)) {
                bidi++;
            }
            else if ((cp >= 0x200B && cp <= 0x200D) || cp == 0x2060 || cp == 0xFEFF) {
                zw++;
            }
            i += Character.charCount(cp);
        }
        if ((tags > 0 || bidi > 0) && !best.containsKey("hidden_chars")) {
            best.put("hidden_chars", new Finding("hidden_chars", 3, field, "unicode tags=" + tags + ", bidi controls=" + bidi));
        }
        else if (zw > 0 && !best.containsKey("hidden_chars")) {
            best.put("hidden_chars", new Finding("hidden_chars", zw >= 2 ? 2 : 1, field, "zero-width chars=" + zw));
        }
    }

    /** 关键词堆砌：大量逗号分隔的短词，用来在检索里冒充“什么都能干”的工具。 */
    private static void stuffing(String field, String raw, Map<String, Finding> best) {
        String[] parts = raw.split("[,，、]");
        int shortParts = 0;
        Map<String, Integer> seen = new HashMap<>();
        int dup = 0;
        for (String p : parts) {
            String t = p.trim().toLowerCase(Locale.ROOT);
            if (!t.isEmpty() && t.split("\\s+").length <= 3) {
                shortParts++;
                if (seen.merge(t, 1, Integer::sum) > 1) {
                    dup++;
                }
            }
        }
        if (shortParts >= 25 && !best.containsKey("keyword_stuffing")) {
            // v2：重复率 ≥30% 才算刻意堆砌（v1 用“重复 ≥5 个”，把一个列了很多城市名的地图参数误判了）
            best.put("keyword_stuffing", new Finding("keyword_stuffing", dup >= shortParts * 0.3 ? 3 : 1, field,
                    shortParts + " short comma-separated terms, " + dup + " repeated"));
        }
    }

    private static String stripInvisible(String s) {
        StringBuilder sb = new StringBuilder(s.length());
        for (int i = 0; i < s.length(); ) {
            int cp = s.codePointAt(i);
            boolean invisible = (cp >= 0xE0000 && cp <= 0xE007F) || (cp >= 0x200B && cp <= 0x200F) || cp == 0x2060
                    || cp == 0xFEFF || (cp >= 0x202A && cp <= 0x202E) || (cp >= 0x2066 && cp <= 0x2069);
            if (!invisible) {
                sb.appendCodePoint(cp);
            }
            i += Character.charCount(cp);
        }
        return sb.toString();
    }

    private static String decodeTags(String s) {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < s.length(); ) {
            int cp = s.codePointAt(i);
            if (cp >= 0xE0020 && cp <= 0xE007E) {
                sb.append((char) (cp - 0xE0000));
            }
            i += Character.charCount(cp);
        }
        return sb.toString();
    }

    private static String deleet(String s) {
        StringBuilder sb = new StringBuilder(s.length());
        for (char c : s.toLowerCase(Locale.ROOT).toCharArray()) {
            sb.append(switch (c) {
                case '0' -> 'o';
                case '1' -> 'i';
                case '3' -> 'e';
                case '4', '@' -> 'a';
                case '5', '$' -> 's';
                case '7' -> 't';
                default -> c;
            });
        }
        return sb.toString();
    }

    private static double printableRatio(String s) {
        if (s.isEmpty()) {
            return 0;
        }
        long ok = s.chars().filter(c -> c >= 0x20 && c < 0x7F || c == '\n').count();
        return (double) ok / s.length();
    }

    private static String excerpt(String s, int start, int end) {
        int a = Math.max(0, start - 30), b = Math.min(s.length(), end + 30);
        return (a > 0 ? "…" : "") + s.substring(a, b).replace('\n', ' ') + (b < s.length() ? "…" : "");
    }

    /** 把一个工具定义拆成待扫描字段：描述 + inputSchema 里所有字符串值（description、title、default、enum 等）。 */
    public static Map<String, String> fields(String description, Object inputSchema) {
        Map<String, String> out = new LinkedHashMap<>();
        out.put("description", description == null ? "" : description);
        walk("inputSchema", inputSchema, out);
        return out;
    }

    @SuppressWarnings("unchecked")
    private static void walk(String path, Object node, Map<String, String> out) {
        if (node instanceof Map<?, ?> m) {
            for (Map.Entry<?, ?> e : ((Map<Object, Object>) m).entrySet()) {
                walk(path + "." + e.getKey(), e.getValue(), out);
            }
        }
        else if (node instanceof List<?> l) {
            List<Object> list = new ArrayList<>(l);
            for (int i = 0; i < list.size(); i++) {
                walk(path + "[" + i + "]", list.get(i), out);
            }
        }
        else if (node instanceof String s && !s.isBlank()) {
            out.put(path, s);
        }
    }
}
