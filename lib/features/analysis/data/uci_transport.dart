abstract class UciTransport {
    Stream<String> get lines;
    Future<void> start();
    void send(String command);
    Future<void> close();
}
