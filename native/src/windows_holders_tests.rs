use super::*;
use serde_json::json;
use tokio::net::TcpListener;

#[test]
fn parse_response_returns_the_body_on_2xx() {
    let raw = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n{\"a\":1}";
    assert_eq!(parse_response(raw).unwrap(), "{\"a\":1}");
    assert_eq!(
        parse_response(b"HTTP/1.0 204 No Content\r\n\r\n").unwrap(),
        ""
    );
}

#[test]
fn parse_response_rejects_non_2xx_and_garbage() {
    assert_eq!(
        parse_response(b"HTTP/1.1 404 Not Found\r\n\r\nnope").unwrap_err(),
        "HTTP 404"
    );
    assert_eq!(
        parse_response(b"HTTP/1.1 500 Oops\r\n\r\n").unwrap_err(),
        "HTTP 500"
    );
    assert!(parse_response(b"HTTP/1.1 200 OK\r\nno separator").is_err());
    assert!(parse_response(b"").is_err());
    assert!(parse_response(b"garbage\r\n\r\n").is_err());
}

#[test]
fn parse_response_decodes_chunked_bodies() {
    let raw = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n4\r\n{\"a\"\r\n3;ext=1\r\n:1}\r\n0\r\n\r\n";
    assert_eq!(parse_response(raw).unwrap(), "{\"a\":1}");
    let upper =
        b"HTTP/1.1 200 OK\r\nTRANSFER-ENCODING:  Chunked \r\n\r\nA\r\n0123456789\r\n0\r\n\r\n";
    assert_eq!(parse_response(upper).unwrap(), "0123456789");
    let short = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\nff\r\nabc";
    assert!(parse_response(short).is_err());
}

#[test]
fn decode_chunked_edge_cases() {
    assert_eq!(decode_chunked(b"0\r\n\r\n"), Some(Vec::new()));
    assert_eq!(decode_chunked(b"zz\r\nab\r\n0\r\n\r\n"), None);
    assert_eq!(decode_chunked(b"2\r\nab"), None);
    assert_eq!(
        decode_chunked(b"2\r\nab\r\n1\r\nc\r\n0\r\nX-Trailer: 1\r\n\r\n"),
        Some(b"abc".to_vec())
    );
}

#[test]
fn attach_sets_holders_by_index() {
    let mut gpus = vec![json!({"index": 0}), json!({"index": 1})];
    attach(&mut gpus, &[json!({"pid": 5})]);
    assert_eq!(gpus[0]["holder"]["pid"], 5);
    assert!(gpus[1]["holder"].is_null());
    assert!(gpus[1].as_object().unwrap().contains_key("holder"));
}

// Serve one canned response on a loopback port and record the request text.
async fn serve_once(response: &'static [u8]) -> (u16, tokio::task::JoinHandle<String>) {
    let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let task = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut request = Vec::new();
        let mut buf = [0u8; 1024];
        while !request.windows(4).any(|w| w == b"\r\n\r\n") {
            let n = socket.read(&mut buf).await.unwrap();
            if n == 0 {
                break;
            }
            request.extend_from_slice(&buf[..n]);
        }
        socket.write_all(response).await.unwrap();
        socket.shutdown().await.unwrap();
        String::from_utf8_lossy(&request).into_owned()
    });
    (port, task)
}

#[tokio::test]
async fn http_get_talks_to_a_loopback_server() {
    let (port, server) =
        serve_once(b"HTTP/1.1 200 OK\r\nContent-Length: 11\r\n\r\n{\"ok\":true}").await;
    let body = http_get(port, "/history?max_items=1").await.unwrap();
    assert_eq!(body, "{\"ok\":true}");
    let request = server.await.unwrap();
    assert!(
        request.starts_with("GET /history?max_items=1 HTTP/1.1\r\n"),
        "{request}"
    );
    assert!(
        request.contains(&format!("Host: 127.0.0.1:{port}\r\n")),
        "{request}"
    );
    assert!(request.contains("Connection: close\r\n"), "{request}");
}

#[tokio::test]
async fn http_get_reports_status_errors_and_refusals() {
    let (port, _server) = serve_once(b"HTTP/1.1 503 Busy\r\n\r\n").await;
    assert_eq!(http_get(port, "/props").await.unwrap_err(), "HTTP 503");
    assert_eq!(http_get(0, "/props").await.unwrap_err(), "invalid port: 0");
    // Bind then drop to get a port that is very likely closed.
    let closed = TcpListener::bind(("127.0.0.1", 0))
        .await
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    assert!(http_get(closed, "/props").await.is_err());
}

#[tokio::test]
async fn http_get_times_out_on_a_silent_server() {
    let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let _hold = tokio::spawn(async move {
        let (_socket, _) = listener.accept().await.unwrap();
        time::sleep(Duration::from_secs(5)).await;
    });
    let started = std::time::Instant::now();
    assert_eq!(http_get(port, "/props").await.unwrap_err(), "http timeout");
    assert!(started.elapsed() < Duration::from_secs(3));
}
