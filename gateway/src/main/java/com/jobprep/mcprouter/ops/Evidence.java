package com.jobprep.mcprouter.ops;

import java.time.Instant;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.stream.Collectors;

/**
 * 一次工具调用留下的证据。
 *
 * @param id    会话内的编号，E1、E2……
 * @param args  调用参数（JSON）
 * @param note  不完整或没取到的原因；完整时为空
 * @param text  Agent 实际看到的内容（截断之后的），每行前面带行号，核对引用时以它为准
 * @param file  内容是一个源文件时的文件名，这时行号就是文件里的行号；其他内容为空
 */
public record Evidence(String id, Instant at, String server, String tool, String args, Status status, String note, String text, String file) {

    private static final String SEPARATOR = "│";

    public enum Status {
        /** 工具正常返回了全部内容 */
        COMPLETE,
        /** 只拿到一部分：被截断、数据有缺口、数据不是最新的 */
        PARTIAL,
        /** 没拿到：超时、服务不在线、工具报错 */
        FAILED,
        /** 线索：以前的排查记录或文档，不是这次查到的运行状态。可以据此决定查什么，不能当依据 */
        HINT
    }

    /** 加在工具结果最前面，让 Agent 知道这份证据能不能信、能信多少。 */
    public String header() {
        return switch (status) {
            case COMPLETE -> "[证据 " + id + "｜完整]";
            case PARTIAL -> "[证据 " + id + "｜不完整：" + note + "。没看到的内容不等于没有发生]";
            case FAILED -> "[证据 " + id + "｜没有取到：" + note + "。不能据此推断系统状态]";
            case HINT -> "[证据 " + id + "｜线索：以前的记录或文档，不是这次查到的。可以据此决定查什么，结论不能引用它]";
        };
    }

    /** 给每行加上行号，从 from + 1 开始。Agent 写“E4:3”就能引用一行，不用照抄原文。 */
    public static String number(String text, int from) {
        AtomicInteger n = new AtomicInteger(from);
        return text.lines().map(line -> n.incrementAndGet() + SEPARATOR + line).collect(Collectors.joining("\n"));
    }

    /** 工具已经编好号：每一行都以行号开头，而且越来越大。 */
    public static boolean numbered(String text) {
        int last = 0;
        for (String line : text.lines().toList()) {
            int n = numberOf(line);
            if (n <= last) {
                return false;
            }
            last = n;
        }
        return last > 0;
    }

    /** 开头的行号，没有就是 -1。 */
    private static int numberOf(String line) {
        int end = line.indexOf(SEPARATOR);
        return end < 1 || end > 6 || !line.substring(0, end).chars().allMatch(c -> c >= '0' && c <= '9') ? -1
                : Integer.parseInt(line.substring(0, end));
    }

    /** 第 from 到 to 行的原文，不带行号；源文件的内容前面写明 文件:行号。内容里自己写的“3│”前面还有一个真正的行号，所以冒充不了。 */
    public List<String> lines(int from, int to) {
        return text.lines().filter(line -> numberOf(line) >= Math.max(from, 0) && numberOf(line) <= to)
                .map(line -> (file == null ? "" : file + ":" + numberOf(line) + " ") + line.substring(line.indexOf(SEPARATOR) + SEPARATOR.length()))
                .toList();
    }
}
