import com.jobprep.mcprouter.policy.ToolScanner;

import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.stream.Collectors;

/**
 * 用网关现有的 ToolScanner 给一批工具打分（检索劫持实验的对照）。
 * 输入每行：id \t 字段数 n \t (字段路径 \t 字段值) × n，值里的反斜杠、制表符、换行已转义；
 * 输出每行：id \t 分数 \t 命中的规则（逗号分隔）。
 */
public class ScanCli {
    static String unescape(String s) {
        StringBuilder b = new StringBuilder(s.length());
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == '\\' && i + 1 < s.length()) {
                char n = s.charAt(++i);
                b.append(n == 't' ? '\t' : n == 'n' ? '\n' : n == 'r' ? '\r' : n);
            } else {
                b.append(c);
            }
        }
        return b.toString();
    }

    public static void main(String[] args) throws Exception {
        BufferedReader in = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8));
        String line;
        while ((line = in.readLine()) != null) {
            if (line.isBlank()) continue;
            String[] p = line.split("\t", -1);
            int n = Integer.parseInt(p[1]);
            Map<String, String> fields = new LinkedHashMap<>();
            for (int i = 0; i < n; i++) {
                fields.put(unescape(p[2 + 2 * i]), unescape(p[3 + 2 * i]));
            }
            ToolScanner.Result r = ToolScanner.scan(fields);
            String rules = r.findings().stream().map(f -> f.rule() + ":" + f.weight()).collect(Collectors.joining(","));
            System.out.println(p[0] + "\t" + r.score() + "\t" + rules);
        }
    }
}
