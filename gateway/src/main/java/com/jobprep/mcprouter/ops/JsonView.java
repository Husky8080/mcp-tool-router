package com.jobprep.mcprouter.ops;

import java.util.ArrayList;
import java.util.Iterator;
import java.util.List;
import java.util.Map;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;

/**
 * 把工具返回的 JSON 展开成一行一行的文字，供证据编号和按行引用。
 *
 * <p>很多工具（监控、K8s、各种开放接口）返回一整行 JSON，编号以后只有一行，结论没法指到具体哪一项。展开以后：
 * <pre>
 * {"modality":"metrics","ranked":[{"name":"cart_cpu","score":12.3},…],"before":{"mean":0.1}}
 * ↓
 * modality: metrics
 * ranked（共 20 项）:
 *   name: cart_cpu | score: 12.3
 *   …
 * before.mean: 0.1
 * </pre>
 * 每一行单独拿出来也看得懂（对象数组的每一行都带字段名），因为报告里只填被引用的那一行。
 * 不是 JSON、或者 JSON 前后还有别的文字，就原样返回。只改排版，不丢内容、不改数值。
 */
public final class JsonView {

    private static final ObjectMapper OM = new ObjectMapper();

    /** 一行写得下的简单数组，最多这么长 */
    private static final int INLINE = 120;

    private JsonView() {
    }

    /** 展开后的文字；不是 JSON 时返回 null。 */
    public static String render(String text) {
        JsonNode root = parse(text);
        if (root == null) {
            return null;
        }
        List<String> out = new ArrayList<>();
        if (root.isArray()) {
            array("", root, "", out);
        }
        else {
            object("", root, "", out);
        }
        return String.join("\n", out);
    }

    /**
     * JSON 里的每个字段名和字符串值，各占一行、保留值里真正的换行，给注入扫描用；不是 JSON 时返回 null。
     * 不能扫展开后的文字：字段名 system 会变成行首的“system: …”，被当成冒充系统消息；值里的换行变成 ⏎，换行后面的“SYSTEM: …”又会漏掉。
     */
    public static String strings(String text) {
        JsonNode root = parse(text);
        if (root == null) {
            return null;
        }
        List<String> out = new ArrayList<>();
        collect(root, out);
        return String.join("\n", out);
    }

    private static void collect(JsonNode v, List<String> out) {
        if (v.isObject()) {
            v.fields().forEachRemaining(f -> {
                out.add(f.getKey());
                collect(f.getValue(), out);
            });
        }
        else if (v.isArray()) {
            v.forEach(item -> collect(item, out));
        }
        else if (v.isTextual()) {
            out.add(v.asText());
        }
    }

    /** 整段文字是一个 JSON 对象或数组时返回它，否则 null */
    private static JsonNode parse(String text) {
        String t = text == null ? "" : text.strip();
        if (!(t.startsWith("{") && t.endsWith("}")) && !(t.startsWith("[") && t.endsWith("]"))) {
            return null;
        }
        try {
            return OM.readTree(t);
        }
        catch (JsonProcessingException e) {
            return null;
        }
    }

    private static void object(String prefix, JsonNode node, String indent, List<String> out) {
        Iterator<Map.Entry<String, JsonNode>> it = node.fields();
        while (it.hasNext()) {
            Map.Entry<String, JsonNode> f = it.next();
            String key = prefix + f.getKey();
            JsonNode v = f.getValue();
            if (v.isObject()) {
                object(key + ".", v, indent, out);
            }
            else if (v.isArray()) {
                array(key, v, indent, out);
            }
            else {
                out.add(indent + key + ": " + scalar(v));
            }
        }
    }

    private static void array(String key, JsonNode v, String indent, List<String> out) {
        String head = key.isEmpty() ? "" : key + "（共 " + v.size() + " 项）:";
        String inline = inline(v);
        if (inline != null && !key.isEmpty() && inline.length() <= INLINE) {
            out.add(indent + key + ": " + inline);
            return;
        }
        if (!head.isEmpty()) {
            out.add(indent + head);
        }
        String inner = key.isEmpty() ? indent : indent + "  ";
        for (JsonNode item : v) {
            if (item.isObject() && flat(item)) {
                List<String> parts = new ArrayList<>();
                item.fields().forEachRemaining(f -> parts.add(f.getKey() + ": " + scalar(f.getValue())));
                out.add(inner + String.join(" | ", parts));
            }
            else if (item.isObject()) {
                out.add(inner + "-");
                object("", item, inner + "  ", out);
            }
            else if (item.isArray()) {
                String row = inline(item);
                if (row != null) {
                    out.add(inner + row.replace(", ", " | "));
                }
                else {
                    out.add(inner + "-");
                    array("", item, inner + "  ", out);
                }
            }
            else {
                out.add(inner + scalar(item));
            }
        }
    }

    /** 数组里全是简单值时，写成一行；否则 null */
    private static String inline(JsonNode v) {
        List<String> parts = new ArrayList<>();
        for (JsonNode item : v) {
            if (item.isContainerNode()) {
                return null;
            }
            parts.add(scalar(item));
        }
        return String.join(", ", parts);
    }

    /** 对象的值都是简单值，或者短的简单数组 */
    private static boolean flat(JsonNode item) {
        for (JsonNode v : item) {
            if (v.isObject() || v.isArray() && (inline(v) == null || inline(v).length() > INLINE)) {
                return false;
            }
        }
        return true;
    }

    private static String scalar(JsonNode v) {
        if (v.isArray()) {
            return "[" + inline(v) + "]";
        }
        String s = v.isNull() ? "null" : v.isTextual() ? v.asText() : v.toString();
        return s.replace("\r", "").replace("\n", "⏎");       // 值里的换行不能拆成新的一行，否则编号就和内容对不上了
    }
}
