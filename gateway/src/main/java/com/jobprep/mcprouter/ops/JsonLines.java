package com.jobprep.mcprouter.ops;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.List;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.ObjectMapper;

/** 只追加的 JSON Lines 文件。写入失败直接抛异常：审批记录写不下来，就不能继续执行。 */
class JsonLines {

    private final Path file;

    private final ObjectMapper om;

    /** 上次启动时最后一行可能只写了一半，第一次写之前先换行，免得新记录接在半行后面一起作废 */
    private String prefix = "\n";

    JsonLines(String file, ObjectMapper om) {
        this.file = Path.of(file);
        this.om = om;
    }

    /** sync 为 true 时等数据真正落盘再返回，断电也不会丢。 */
    synchronized void append(Object record, boolean sync) {
        try {
            if (file.getParent() != null) {
                Files.createDirectories(file.getParent());
            }
            byte[] line = (prefix + om.writeValueAsString(record) + "\n").getBytes(StandardCharsets.UTF_8);
            try (FileChannel ch = FileChannel.open(file, StandardOpenOption.CREATE, StandardOpenOption.WRITE, StandardOpenOption.APPEND)) {
                ByteBuffer buf = ByteBuffer.wrap(line);
                while (buf.hasRemaining()) {
                    ch.write(buf);
                }
                if (sync) {
                    ch.force(false);
                }
            }
            prefix = "";
        }
        catch (IOException e) {
            throw new UncheckedIOException("写入 " + file + " 失败", e);
        }
    }

    /** 进程在写一半时被杀，最后一行可能不完整，跳过它。 */
    <T> List<T> read(Class<T> type) {
        List<T> out = new ArrayList<>();
        if (!Files.exists(file)) {
            return out;
        }
        try {
            for (String line : Files.readAllLines(file, StandardCharsets.UTF_8)) {
                if (line.isBlank()) {
                    continue;
                }
                try {
                    out.add(om.readValue(line, type));
                }
                catch (JsonProcessingException e) {
                    // 不完整的行
                }
            }
            return out;
        }
        catch (IOException e) {
            throw new UncheckedIOException("读取 " + file + " 失败", e);
        }
    }
}
