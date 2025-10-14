#ifndef VCI_INTERCEPTOR_CONNECTION_H
#define VCI_INTERCEPTOR_CONNECTION_H

#include <unordered_map>

#include <boost/asio.hpp>
#include <boost/asio/strand.hpp>
#include <boost/asio/spawn.hpp>
#include <boost/beast/core.hpp>
#include <boost/beast/websocket.hpp>

#include <interceptor/message.h>
#include <interceptor/handler.h>

namespace vci {
namespace interceptor {

class Connection;

class ConnectionHolder {
  friend class Connection;
  friend class ClientConnection;
  friend class ServerConnection;

protected:
  /**
   * @brief Handle that the connection was opened correctly
   */
  virtual void connection_opened(std::shared_ptr<Connection> connection) = 0;

  /**
   * @brief Handle that the connection was not opened correctly
   */
  virtual void connection_not_opened(std::shared_ptr<Connection> connection) = 0;

  /**
   * @brief Handle that the connection was closed normal (graceful=true) or error (graceful=false)
   */
  virtual void connection_closed(std::shared_ptr<Connection> connection, bool graceful, bool await_handler) = 0;

  /**
   * @brief Return message handler
   */
  virtual std::shared_ptr<MessageHandler> handler() = 0;
};


class Connection : public std::enable_shared_from_this<Connection> {
public:
  Connection(
    std::shared_ptr<boost::asio::io_context> ioc_net,
    std::shared_ptr<boost::asio::io_context> ioc_handler,
    std::shared_ptr<boost::asio::strand<boost::asio::io_context::executor_type>> strand_net,
    boost::asio::ip::tcp::socket&& socket,
    std::weak_ptr<ConnectionHolder> connection_holder);
  virtual ~Connection();

  virtual void Run() = 0;
  bool IsOpen();
  void stop();

  std::shared_ptr<MessagePromise> async_send(
    std::shared_ptr<MessageOut> message,
    MessageCallbackType callback = nullptr,
    int timeout_ms = 0,
    bool send_and_forget = false);
  void async_send_and_forget(std::shared_ptr<MessageOut> message);
  float Ping();

protected:
  static std::shared_ptr<MessageHandler> GetHandler(std::weak_ptr<Connection> connection);
  /**
   * @brief Called after the initial handshake is performed
   * 
   * Needs to be called from strand_net_
   */
  void OnAccept(boost::beast::error_code ec);

  void DoRead();
  void OnRead(boost::beast::error_code ec, std::size_t bytes_transferred);
  void FindAndExecuteCallback(std::shared_ptr<MessageIn> message);

  void DoSend();

  bool is_open_;
  std::shared_ptr<Buffer> current_buffer_;
  std::shared_ptr<boost::asio::io_context> ioc_net_;
  std::shared_ptr<boost::asio::io_context> ioc_handler_;
  std::shared_ptr<boost::asio::strand<boost::asio::io_context::executor_type>> strand_net_;
  boost::beast::websocket::stream<boost::beast::tcp_stream> ws_;
  std::weak_ptr<ConnectionHolder> connection_holder_;

  std::unordered_map<int, std::shared_ptr<MessagePromise>> promise_map_;
  std::mutex promise_map_mutex_;

  std::string endpoint_address_;
  int endpoint_port_;

  std::queue<std::shared_ptr<SendBuffer>> send_queue_;
  std::mutex send_queue_mutex_;
  bool is_sending_ = false;
};


} // namespace interceptor
} // namespace vci

#endif // VCI_INTERCEPTOR_CONNECTION_H
