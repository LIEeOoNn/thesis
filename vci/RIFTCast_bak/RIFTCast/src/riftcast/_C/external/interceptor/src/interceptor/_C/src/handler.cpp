#include <interceptor/connection.h>
#include <interceptor/handler.h>

namespace vci {
namespace interceptor {

bool MessageHandler::dispatch(std::shared_ptr<MessageIn> message) {
  auto it = message_handler_lookup_.find(message->path());
  if (it != message_handler_lookup_.end()) {
    auto func = it->second;
    func(message);
    return true;
  } else {
    return OnMessage(message);
  }
}

void MessageHandler::add_message_handler(std::string path, HandlerFunc func) {
  message_handler_lookup_.insert({path, func});
}

bool PyMessageHandler::dispatch(std::shared_ptr<MessageIn> message) {
  register_python_handlers();
  return MessageHandler::dispatch(message);
}

void PyMessageHandler::OnConnect(std::shared_ptr<Connection> connection) {
  PYBIND11_OVERRIDE(void, MessageHandler, OnConnect, connection);
}

void PyMessageHandler::OnDisconnect(std::shared_ptr<Connection> connection, bool graceful) {
  PYBIND11_OVERRIDE(void, MessageHandler, OnDisconnect, connection, graceful);
}

bool PyMessageHandler::OnMessage(std::shared_ptr<MessageIn> message) {
  PYBIND11_OVERRIDE(bool, MessageHandler, OnMessage, message);
}

void PyMessageHandler::OnError(std::shared_ptr<MessageIn> message) {
  PYBIND11_OVERRIDE(void, MessageHandler, OnError, message);
}

void PyMessageHandler::register_python_handlers() {
  if (!handlers_registered_) {
    pybind11::gil_scoped_acquire acquire;
    auto self = pybind11::cast(this);
    auto cls = self.get_type();
    auto attributes = pybind11::dict(cls.attr("__dict__"));
    for (auto attr : attributes) {
      std::string name = pybind11::str(attr.first);
      pybind11::object value = pybind11::reinterpret_borrow<pybind11::object>(attr.second);
      if (pybind11::hasattr(value, "_path_handler")) {
        std::string path = pybind11::str(value.attr("_path_handler"));
        pybind11::function func = self.attr(name.c_str());
        add_message_handler(path, [func](std::shared_ptr<MessageIn> message) {
          pybind11::gil_scoped_acquire acquire;
          func(message);
        });
      }
    }
    handlers_registered_ = true;
  }
}

pybind11::object path_handler(const std::string &path) {
  return pybind11::cpp_function([path](pybind11::function func) -> pybind11::function {
    func.attr("_path_handler") = pybind11::str(path);
    return func;
  });
}

}  // namespace interceptor
}  // namespace vci
