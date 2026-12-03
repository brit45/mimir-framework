#pragma once

// Synchronous JSON client for the shared native bridge. Uses only .NET SDK APIs.
inline constexpr const char* kMimirCSharpClient = R"CS(
public sealed class MimirObject : DynamicObject, IDictionary<string, object> {
    private readonly Dictionary<string, object> values = new Dictionary<string, object>();
    public object this[string key] { get => values[key]; set => values[key] = value; }
    public ICollection<string> Keys => values.Keys;
    public ICollection<object> Values => values.Values;
    public int Count => values.Count;
    public bool IsReadOnly => false;
    public bool ContainsKey(string key) => values.ContainsKey(key);
    public bool TryGetValue(string key, out object value) => values.TryGetValue(key, out value);
    public void Add(string key, object value) => values.Add(key, value);
    public bool Remove(string key) => values.Remove(key);
    public void Add(KeyValuePair<string, object> entry) => ((ICollection<KeyValuePair<string, object>>)values).Add(entry);
    public bool Remove(KeyValuePair<string, object> entry) => ((ICollection<KeyValuePair<string, object>>)values).Remove(entry);
    public bool Contains(KeyValuePair<string, object> entry) => ((ICollection<KeyValuePair<string, object>>)values).Contains(entry);
    public void CopyTo(KeyValuePair<string, object>[] output, int offset) => ((ICollection<KeyValuePair<string, object>>)values).CopyTo(output, offset);
    public void Clear() => values.Clear();
    public override bool TryGetMember(GetMemberBinder binder, out object result) => values.TryGetValue(binder.Name, out result);
    public override bool TrySetMember(SetMemberBinder binder, object value) { values[binder.Name] = value; return true; }
    public override bool TryInvokeMember(InvokeMemberBinder binder, object[] args, out object result) {
        if (values.TryGetValue(binder.Name, out var value) && value is MimirFunction function) {
            result = function.Call(args); return true;
        }
        result = null; return false;
    }
    public IEnumerator<KeyValuePair<string, object>> GetEnumerator() => values.GetEnumerator();
    System.Collections.IEnumerator System.Collections.IEnumerable.GetEnumerator() => GetEnumerator();
}
public sealed class MimirFunction : DynamicObject {
    private readonly MimirClient client;
    private readonly long id;
    public MimirFunction(MimirClient client, long id) { this.client = client; this.id = id; }
    public object Call(params object[] args) => client.Call(id, args, false);
    public object[] results(params object[] args) => (object[])client.Call(id, args, true);
    public override bool TryInvoke(InvokeBinder binder, object[] args, out object result) { result = Call(args); return true; }
}
public sealed class MimirClient : IDisposable {
    private readonly System.Net.Sockets.Socket socket;
    private readonly StreamReader reader;
    private readonly StreamWriter writer;
    private readonly object gate = new object();
    private readonly string session;
    public MimirObject Globals { get; }
    public MimirClient() {
        socket = new System.Net.Sockets.Socket(new System.Net.Sockets.SafeSocketHandle(new IntPtr(3), false));
        var stream = new System.Net.Sockets.NetworkStream(socket, false);
        reader = new StreamReader(stream, new System.Text.UTF8Encoding(false, true), false, 65536, true);
        writer = new StreamWriter(stream, new System.Text.UTF8Encoding(false, true), 65536, true) { AutoFlush = true, NewLine = "\n" };
        using var initial = JsonDocument.Parse(Receive());
        session = initial.RootElement.GetProperty("session").GetString();
        Globals = (MimirObject)Hydrate(initial.RootElement.GetProperty("globals"));
        var mimir = (MimirObject)Globals["Mimir"];
        ((MimirObject)mimir["Architectures"])["create"] = ((MimirObject)mimir["Model"])["create"];
    }
    private string Receive() => reader.ReadLine() ?? throw new IOException("Mimir native bridge disconnected");
    private object Hydrate(JsonElement value) {
        switch (value.ValueKind) {
            case JsonValueKind.Null: return null;
            case JsonValueKind.True: return true;
            case JsonValueKind.False: return false;
            case JsonValueKind.String: return value.GetString();
            case JsonValueKind.Number:
                if (value.TryGetInt64(out var integer)) return integer;
                return value.GetDouble();
            case JsonValueKind.Array:
                var list = new List<object>();
                foreach (var item in value.EnumerateArray()) list.Add(Hydrate(item));
                return list;
            case JsonValueKind.Object:
                if (value.TryGetProperty("$mimir_session", out var owner) && owner.GetString() == session &&
                    value.TryGetProperty("$mimir_function", out var function)) return new MimirFunction(this, function.GetInt64());
                var result = new MimirObject();
                foreach (var property in value.EnumerateObject()) result[property.Name] = Hydrate(property.Value);
                return result;
            default: throw new InvalidDataException("Unsupported Mimir JSON value");
        }
    }
    private object Normalize(object value, int depth = 0) {
        if (depth > 64) throw new ArgumentException("Mimir value nesting exceeds 64");
        if (value is MimirFunction) throw new ArgumentException("Native Mimir functions cannot be sent as arguments");
        if (value is IEnumerable<float> || value is IEnumerable<double>) return new Dictionary<string, object> {
            ["$mimir_array_kind"] = "float", ["$mimir_session"] = session, ["data"] = value
        };
        if (value is MimirObject map) {
            var objectValue = new Dictionary<string, object>();
            foreach (var entry in map) objectValue[entry.Key] = Normalize(entry.Value, depth + 1);
            return objectValue;
        }
        if (value is System.Collections.IDictionary dictionary) {
            var objectValue = new Dictionary<string, object>();
            foreach (System.Collections.DictionaryEntry entry in dictionary) {
                if (!(entry.Key is string key)) throw new ArgumentException("Mimir object keys must be strings");
                objectValue[key] = Normalize(entry.Value, depth + 1);
            }
            return objectValue;
        }
        if (value is System.Collections.IEnumerable list && !(value is string)) {
            var array = new List<object>();
            foreach (var entry in list) array.Add(Normalize(entry, depth + 1));
            return array;
        }
        if (value != null && !(value is string) && !value.GetType().IsValueType) {
            var objectValue = new Dictionary<string, object>();
            foreach (var property in value.GetType().GetProperties())
                if (property.CanRead && property.GetIndexParameters().Length == 0)
                    objectValue[property.Name] = Normalize(property.GetValue(value), depth + 1);
            return objectValue;
        }
        return value;
    }
    public object Call(long function, object[] args, bool raw) {
        lock (gate) {
            var request = new Dictionary<string, object> { ["function"] = function, ["args"] = Normalize(args) };
            writer.WriteLine(JsonSerializer.Serialize(request));
            using var document = JsonDocument.Parse(Receive());
            var reply = document.RootElement;
            if (reply.TryGetProperty("error", out var error)) throw new InvalidOperationException(error.GetString());
            var values = (List<object>)Hydrate(reply.GetProperty("results"));
            if (raw) return values.ToArray();
            if (values.Count >= 2 && (values[0] == null || values[0] is bool flag && !flag) && values[1] is string message)
                throw new InvalidOperationException(message);
            return values.Count == 0 ? null : values.Count == 1 ? values[0] : values.ToArray();
        }
    }
    public void Dispose() { writer.Dispose(); reader.Dispose(); socket.Dispose(); }
}
)CS";
