#ifndef VCI_INTERCEPTOR_HANDLER_H
#define VCI_INTERCEPTOR_HANDLER_H

#include <interceptor/message.h>
#include <pybind11/functional.h>
#include <pybind11/pybind11.h>

#include <iostream>

namespace vci {
namespace interceptor {

class Connection;

using HandlerFunc = std::function<void(std::shared_ptr<MessageIn>)>;

class MessageHandler {
 public:
  virtual bool dispatch(std::shared_ptr<MessageIn> message);

  virtual void OnConnect(std::shared_ptr<Connection> connection) {};
  virtual void OnDisconnect(std::shared_ptr<Connection> connection, bool graceful) {};
  virtual bool OnMessage(std::shared_ptr<MessageIn> message) { return false; };
  virtual void OnError(std::shared_ptr<MessageIn> message) {};

 protected:
  void add_message_handler(std::string path, HandlerFunc func);

 private:
  std::unordered_map<std::string, HandlerFunc> message_handler_lookup_;
};

class PyMessageHandler : public MessageHandler {
 public:
  using MessageHandler::MessageHandler;
  bool dispatch(std::shared_ptr<MessageIn> message) override;

  void OnConnect(std::shared_ptr<Connection> connection) override;
  void OnDisconnect(std::shared_ptr<Connection> connection, bool graceful) override;
  bool OnMessage(std::shared_ptr<MessageIn> message) override;
  void OnError(std::shared_ptr<MessageIn> message) override;
  void register_python_handlers();

 private:
  bool handlers_registered_ = false;  // Flag to avoid multiple registrations of handlers.
};

/**
 * @brief A decorator function that tags functions with their path.
 * @param path The path of the message.
 * @return The wrapping function.
 */
pybind11::object path_handler(const std::string &path);

}  // namespace interceptor
}  // namespace vci

#endif  // VCI_INTERCEPTOR_HANDLER_H
