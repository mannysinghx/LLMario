"""Windows host for the bundled Studio page. No HTTP listener or remote navigation."""
import json
from pathlib import Path
import sys
from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication
from PySide6.QtWebEngineCore import QWebEnginePage
from PySide6.QtWebEngineWidgets import QWebEngineView
from release_version import APP_NAME
from studio_host import Studio, PENDING, UI

INDEX = QUrl.fromLocalFile(str(UI / "index.html"))


class LocalPage(QWebEnginePage):
    def acceptNavigationRequest(self, url, kind, main):
        return main and url == INDEX

    def createWindow(self, kind):
        return None


def run(state, engine_loop):
    test = sys.argv[1:2] == ["--studio-test"]
    check = None
    if test and sys.argv[2:] == ["--qwen"]:
        import traceback
        def on_failure(kind, error, tb):
            with Path("studio-stages.txt").open("a") as trace:
                traceback.print_exception(kind,error,tb,file=trace)
            QApplication.exit(5)
        sys.excepthook = on_failure
        import windows_e2e
        check = windows_e2e.Check()
        state = check.state
    app = QApplication([sys.argv[0]])
    view = QWebEngineView()
    page = LocalPage(view)
    view.setPage(page)
    view.setContextMenuPolicy(Qt.NoContextMenu)
    view.setWindowTitle(APP_NAME)
    view.setWindowIcon(QIcon(str(UI.parent / "brand.png")))
    view.resize(1180, 760)
    view.setMinimumSize(840, 560)
    studio = Studio(state, engine_loop)
    timer = QTimer(view)
    waiting = False

    def process(payload):
        nonlocal waiting
        if studio.closing or not payload or page.url() != INDEX:
            waiting = False
            return
        requests, ready, results = json.loads(payload)
        for request, op, data in requests:
            try:
                if check:
                    with Path("studio-stages.txt").open("a") as trace:
                        print(op,file=trace)
                if check and op=="folder":
                    QTimer.singleShot(150,check.choose)
                value = studio.dispatch(op, data, request)
                if value is not PENDING:
                    studio.events.put(("result", [request, value, None]))
            except Exception as exc:
                studio.events.put(("result", [request, None, str(exc)[:500]]))
        waiting = False
        if check and results:
            timer.stop()
            app.exit(check.finish(results,studio))
        elif check and ready and not check.started:
            check.started=True
            page.runJavaScript(windows_e2e.SCRIPT)
        elif test and not check and ready:
            Path(sys.argv[2]).write_text("Studio catalog ready")
            app.quit()

    # A native dialog can spin a nested Qt event loop. Leave Chromium's
    # JavaScript callback before entering the dispatcher.
    def schedule(payload):
        QTimer.singleShot(0,lambda:process(payload))

    def poll():
        nonlocal waiting
        if waiting or page.url() != INDEX or studio.closing:
            return
        waiting = True
        events = studio.drain()
        if check and events:
            with Path("studio-stages.txt").open("a") as trace:
                print([event for event,value in events],file=trace)
        script = ("receive(" + json.dumps(events) + ");" if events else "")
        page.runJavaScript(script + "JSON.stringify([windowsRequests.splice(0),catalog.length>0 && !!document.querySelector('#hw-line').textContent && !requests.size,window.testResult])", 0, schedule)

    timer.timeout.connect(poll)
    page.loadFinished.connect(lambda ok: timer.start(32) if ok else app.exit(2))
    app.aboutToQuit.connect(studio.close)
    if test:
        QTimer.singleShot(225000 if check else 45000, lambda: app.exit(3))
    view.load(INDEX)
    view.show()
    return app.exec()
